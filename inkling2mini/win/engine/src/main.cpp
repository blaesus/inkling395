// inkling: the command-line driver.
//
//   inkling --model M.gguf --tokens 1,2,3 [--n 32] [--backend gpu|cpu] [--top 5] [--json out.json] [--ctx 4096]
//   inkling --model M.gguf --check --tokens 1,2,3 [--n 4]      GPU against the CPU reference, op by op
//   inkling --model M.gguf --check-prefill --tokens-file F [--n 8]   batched prefill against one token at a time
//   inkling --model DIR --spec DIR/mtp.safetensors ...         speculative decoding with the official drafter
//   inkling --model DIR --serve [--spec ...] [--ctx N] [--rewind N]   the engine behind front/inkfront.py (serve.cpp)
//
// The GPU backend runs the prompt in batched chunks; --serial runs it one token at a time instead.
// --model takes a GGUF file or the official checkpoint's directory; --nvfp4-as-mxfp4 (official only) requantises
// its NVFP4 experts to MXFP4 at load, as AMD's ROCm blog does for MI350, to measure what that costs here;
// --dense-q8 (official only) requantises its BF16 attention projections and output head to Q8_0, for speed.
//
// Greedy decoding. --json writes, per generated position, the chosen token and the top log-probabilities,
// for ref/compare.py to set beside llama.cpp's.
#include "common.h"
#include "cpu_ref.h"
#include "draft.h"
#include "engine.h"
#include "model.h"
#include "serve.h"
#include "vocab.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

using namespace ink;

namespace {

struct Args {
    std::string model, json, tokens, tokens_file, backend = "gpu";
    std::string draft;      // --draft-eval mtp.safetensors: measure the drafter's acceptance (draft.h)
    std::string spec;       // --spec mtp.safetensors: speculative decoding with the drafter and the verify pass
    std::string routes;     // --routes FILE: each generated token's 8 expert ids at every visit, a line a token
    int n = 32, top = 5, ctx = 4096;
    int spec_width = 4;     // --spec-width W: tokens a verify pass takes (the anchor and W - 1 drafts), 2 to 8
    bool draft_cpu = false; // --draft-cpu: the drafter on the CPU (draft.cpp, the reference) instead of the GPU
    bool draft_compare = false;   // --draft-compare: both drafters; the GPU's drafts are used, the CPU's compared
    bool check = false, check_prefill = false, quiet = false, serial = false, profile = false, serve = false;
    int rewind = 7680;      // --rewind N (--serve): positions a conversation can go back past the window
    OfficialOptions off;    // --nvfp4-as-mxfp4, --dense-q8 (gguf.h)
};

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            INK_CHECK(i + 1 < argc, "missing value for " + k);
            return argv[++i];
        };
        if (k == "--model") a.model = next();
        else if (k == "--tokens") a.tokens = next();
        else if (k == "--tokens-file") a.tokens_file = next();
        else if (k == "--n") a.n = std::stoi(next());
        else if (k == "--top") a.top = std::stoi(next());
        else if (k == "--ctx") a.ctx = std::stoi(next());
        else if (k == "--json") a.json = next();
        else if (k == "--routes") a.routes = next();
        else if (k == "--draft-eval") a.draft = next();
        else if (k == "--spec") a.spec = next();
        else if (k == "--spec-width") a.spec_width = std::stoi(next());
        else if (k == "--draft-cpu") a.draft_cpu = true;
        else if (k == "--draft-compare") a.draft_compare = true;
        else if (k == "--backend") a.backend = next();
        else if (k == "--check") a.check = true;
        else if (k == "--check-prefill") a.check_prefill = true;
        else if (k == "--serial") a.serial = true;
        else if (k == "--nvfp4-as-mxfp4") a.off.nvfp4_as_mxfp4 = true;
        else if (k == "--dense-q8") a.off.dense_q8 = true;
        else if (k == "--profile") a.profile = true;
        else if (k == "--quiet") a.quiet = true;
        else if (k == "--serve") a.serve = true;
        else if (k == "--rewind") a.rewind = std::stoi(next());
        else fail("unknown argument " + k);
    }
    INK_CHECK(!a.model.empty(), "--model is required");
    return a;
}

std::vector<int> parse_tokens(const std::string & s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t b = item.find_first_not_of(" \t\r\n[]");
        size_t e = item.find_last_not_of(" \t\r\n[]");
        if (b == std::string::npos) continue;
        out.push_back(std::stoi(item.substr(b, e - b + 1)));
    }
    return out;
}

std::string json_escape(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); o += buf; }
        else o += char(c);
    }
    return o;
}

struct Top { int id; float logprob; };

std::vector<Top> top_k(const std::vector<float> & logits, int k) {
    float mx = -INFINITY;
    for (float l : logits) mx = std::max(mx, l);
    double sum = 0.0;
    for (float l : logits) sum += std::exp(double(l - mx));
    const float lse = mx + float(std::log(sum));
    std::vector<int> idx(logits.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = int(i);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    std::vector<Top> out;
    for (int i = 0; i < k; ++i) out.push_back({idx[i], logits[idx[i]] - lse});
    return out;
}

// GPU against the CPU reference on the same tokens: every traced intermediate, relative L2 error
int run_check(const Model & m, const Args & a, const std::vector<int> & prompt) {
    ThreadPool pool;
    CpuRef ref(m, a.ctx, pool);
    Engine eng(m, a.ctx);
    std::vector<float> lr, lg;
    std::map<std::string, std::vector<float>> cpu_vals;
    auto key = [](const char * name, int vi) { return std::string(name) + "@" + std::to_string(vi); };
    int worst_step = -1;
    double worst = 0.0;
    const int steps = std::min<int>(int(prompt.size()), std::max(1, a.n));
    for (int s = 0; s < steps; ++s) {
        cpu_vals.clear();
        ref.step(prompt[s], lr, [&](const char * name, int vi, const float * d, int n) {
            cpu_vals[key(name, vi)].assign(d, d + n);
        });
        std::map<std::string, double> errs;
        eng.step(prompt[s], lg, [&](const char * name, int vi, const float * d, int n) {
            auto it = cpu_vals.find(key(name, vi));
            if (it == cpu_vals.end()) return;
            double num = 0, den = 0;
            for (int i = 0; i < n; ++i) {
                const double diff = double(d[i]) - it->second[i];
                num += diff * diff;
                den += double(it->second[i]) * it->second[i];
            }
            errs[key(name, vi)] = std::sqrt(num / std::max(den, 1e-30));
        });
        double num = 0, den = 0;
        for (int i = 0; i < kVocab; ++i) { num += double(lg[i] - lr[i]) * (lg[i] - lr[i]); den += double(lr[i]) * lr[i]; }
        const double lerr = std::sqrt(num / den);
        const int ar = int(std::max_element(lr.begin(), lr.end()) - lr.begin());
        const int ag = int(std::max_element(lg.begin(), lg.end()) - lg.begin());
        std::printf("step %d token %d: logits rel err %.3e, argmax cpu %d gpu %d%s\n", s, prompt[s], lerr, ar, ag,
                    ar == ag ? "" : "  <-- differs");
        // the first ops past 1e-3, in order
        int shown = 0;
        for (auto & [k, e] : errs) {
            if (e > 1e-3 && shown < 12) { std::printf("    %-24s %.3e\n", k.c_str(), e); ++shown; }
        }
        if (lerr > worst) { worst = lerr; worst_step = s; }
    }
    std::printf("worst logits rel err %.3e at step %d\n", worst, worst_step);
    return worst < 1e-2 ? 0 : 1;
}

double rel_err(const std::vector<float> & a, const std::vector<float> & ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { num += double(a[i] - ref[i]) * (a[i] - ref[i]); den += double(ref[i]) * ref[i]; }
    return std::sqrt(num / std::max(den, 1e-30));
}

int argmax(const std::vector<float> & v) { return int(std::max_element(v.begin(), v.end()) - v.begin()); }

// batched prefill against one token at a time, on the same engine: the prompt's last logits, then n greedy
// decode steps after each (which checks the KV, ring and convolution state the prefill leaves behind)
int run_check_prefill(const Model & m, const Args & a, const std::vector<int> & prompt) {
    Engine eng(m, a.ctx);
    std::vector<float> lb, ls;
    std::vector<std::vector<float>> after_b, after_s;
    double t0 = now_s();
    eng.prefill(prompt, lb);
    const double tb = now_s() - t0;
    std::vector<float> l = lb;
    for (int i = 0; i < a.n; ++i) { after_b.push_back(l); eng.step(argmax(l), l); }

    // the batched path's streams, to set beside the serial path's
    std::map<std::string, std::vector<float>> bvals;
    const bool one_chunk = prompt.size() <= 512;
    if (one_chunk) {
        eng.prefill_debug([&](const char * name, int vi, int row, const float * d, int n) {
            bvals[std::string(name) + "@" + std::to_string(vi) + "#" + std::to_string(row)].assign(d, d + n);
        });
    }
    std::vector<std::string> first_bad;
    std::map<std::string, std::vector<float>> srouter;
    const std::vector<Visit> sched = Model::schedule();
    eng.reset();
    t0 = now_s();
    for (size_t t = 0; t < prompt.size(); ++t) {
        if (!one_chunk) { eng.step(prompt[t], ls); continue; }
        eng.step(prompt[t], ls, [&](const char * name, int vi, const float * d, int n) {
            const std::string nm = name;
            if (nm == "router") { srouter[std::to_string(vi) + "#" + std::to_string(t)].assign(d, d + n); return; }
            if (nm != "l_out" && nm != "moe_ids") return;
            const std::string k = nm + "@" + std::to_string(vi) + "#" + std::to_string(t);
            auto it = bvals.find(k);
            if (it == bvals.end()) return;
            const std::vector<float> ref(d, d + n);
            const double e = nm == "moe_ids" ? (std::vector<float>(d, d + n) == it->second ? 0.0 : 1.0) : rel_err(it->second, ref);
            if (e > 1e-3 && first_bad.size() < 16) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "token %zu visit %d %s: %.3e", t, vi, name, e);
                std::string line = buf;
                if (nm == "moe_ids") {
                    line += "  batched";
                    for (float f : it->second) line += " " + std::to_string(int(f));
                    line += "  serial";
                    for (float f : ref) line += " " + std::to_string(int(f));
                    // the selection score (sigmoid + bias) of the experts the two paths disagree on, in both paths
                    const std::string rk = std::to_string(vi) + "#" + std::to_string(t);
                    const std::vector<float> & rb = bvals["router@" + rk];
                    const std::vector<float> & rs = srouter[rk];
                    const W & bias = m.layers[sched[vi].layer].exp_probs_b;
                    const float * bp = bias ? reinterpret_cast<const float *>(bias.t->data) : nullptr;
                    auto sel = [&](const std::vector<float> & r, int e) { return 1.0 / (1.0 + std::exp(-double(r[e]))) + (bp ? bp[e] : 0.0); };
                    for (int e : {int(it->second[7]), int(ref[7])}) {
                        char b2[128];
                        std::snprintf(b2, sizeof b2, "\n      expert %3d: score batched %.9f serial %.9f", e, sel(rb, e), sel(rs, e));
                        line += b2;
                    }
                }
                first_bad.push_back(line);
            }
        });
    }
    const double ts = now_s() - t0;
    for (const std::string & b : first_bad) std::printf("  diverges: %s\n", b.c_str());
    l = ls;
    for (int i = 0; i < a.n; ++i) { after_s.push_back(l); eng.step(argmax(l), l); }

    std::printf("prompt %zu tokens: batched %.2f s (%.1f tok/s), serial %.2f s (%.1f tok/s)\n", prompt.size(), tb,
                prompt.size() / tb, ts, prompt.size() / ts);
    double worst = 0;
    int same = 0;
    for (int i = 0; i < a.n; ++i) {
        const double e = rel_err(after_b[i], after_s[i]);
        worst = std::max(worst, e);
        const int ab = argmax(after_b[i]), as = argmax(after_s[i]);
        same += ab == as;
        std::printf("  step %d: logits rel err %.3e, argmax batched %d serial %d%s\n", i, e, ab, as, ab == as ? "" : "  <-- differs");
    }
    std::printf("worst %.3e, %d/%d argmax equal\n", worst, same, a.n);
    return worst < 1e-2 ? 0 : 1;
}

} // namespace

// Speculative decoding, measured: the GPU runs the target one token at a time (traced, for the drafter's
// features), and at each point where greedy speculative decoding would draft, the CPU drafter drafts 7 tokens; the
// target's own greedy tokens then decide how many it accepts. The text is plain greedy decoding's by
// construction; what is counted is the accepted drafts a step, so the steps a verify-everything engine would take.
int run_draft_eval(const Model & m, const Args & a, const std::vector<int> & prompt) {
    ThreadPool pool;
    Engine eng(m, a.ctx);
    CpuDraft dr(m, a.draft, a.ctx, pool);
    std::vector<float> taps(size_t(kDraftTaps) * kEmbd), logits;
    auto feed = [&](int tok, int pos) {
        eng.step(tok, logits, [&](const char * name, int vi, const float * d, int n) {
            if (std::strcmp(name, "visit_in") == 0) {
                for (int t = 0; t < kDraftTaps - 1; ++t)
                    if (vi == kDraftTapVisits[t]) std::copy(d, d + n, taps.begin() + size_t(t) * kEmbd);
            } else if (std::strcmp(name, "result_norm") == 0) {
                std::copy(d, d + n, taps.begin() + size_t(kDraftTaps - 1) * kEmbd);
            }
        });
        dr.commit(pos, taps.data());
    };
    double t0 = now_s();
    for (size_t i = 0; i < prompt.size(); ++i) feed(prompt[i], int(i));
    std::fprintf(stderr, "prompt %zu tokens, traced, in %.1f s\n", prompt.size(), now_s() - t0);
    int P = int(prompt.size());
    int anchor = argmax(logits);
    std::vector<int> out{anchor}, hist(kDraftBlock, 0);
    int steps = 0;
    double t_draft = 0;
    while (int(out.size()) < a.n && uint32_t(anchor) != m.hp.eos) {
        t0 = now_s();
        const std::vector<int> d = dr.draft(anchor, P);
        t_draft += now_s() - t0;
        feed(anchor, P);
        int g = argmax(logits), k = 0;
        while (k < kDraftBlock - 1 && g == d[k] && uint32_t(g) != m.hp.eos) {
            out.push_back(g);
            feed(g, P + 1 + k);
            g = argmax(logits);
            ++k;
        }
        ++hist[k];
        ++steps;
        P += k + 1;
        anchor = g;
        out.push_back(g);
        if (!a.quiet) {
            std::string sd;
            for (int j = 0; j < kDraftBlock - 1; ++j) sd += (j < k ? '+' : j == k ? 'x' : '.');
            std::printf("step %3d: accepted %d %s\n", steps, k, sd.c_str());
            std::fflush(stdout);
        }
    }
    int acc = 0;
    for (int k = 0; k < kDraftBlock; ++k) acc += k * hist[k];
    std::printf("%d steps, %zu tokens: %.2f accepted drafts a step, %.2f tokens a step; drafting %.0f ms a step (CPU)\n",
                steps, out.size(), double(acc) / steps, double(out.size()) / steps, 1e3 * t_draft / steps);
    std::printf("accepted:");
    for (int k = 0; k < kDraftBlock; ++k) std::printf(" %d:%d", k, hist[k]);
    std::printf("\n");
    if (!a.json.empty()) {
        std::ofstream f(a.json);
        f << "{\"tokens\": [";
        for (size_t i = 0; i < out.size(); ++i) f << (i ? ", " : "") << out[i];
        f << "]}\n";
    }
    return 0;
}

// Speculative decoding: the drafter proposes 7 tokens after the last one; the target verifies the 8 as one
// block (Engine::verify) and keeps the longest prefix its own greedy choices agree with, plus its choice after
// that. The output is the target's greedy decoding (up to the verify pass's own rounding).
int run_spec(const Model & m, const Args & a, const Vocab & vocab, const std::vector<int> & prompt) {
    ThreadPool pool;
    Engine eng(m, a.ctx, a.profile, a.draft_cpu ? std::string() : a.spec);
    std::unique_ptr<CpuDraft> cdr;
    if (a.draft_cpu || a.draft_compare) cdr = std::make_unique<CpuDraft>(m, a.spec, a.ctx, pool);
    std::vector<int> agree(kDraftBlock, 0);   // --draft-compare: steps whose first k drafts are the same
    Engine::Taps commit;
    if (cdr) commit = [&](int pos, const float * taps) { cdr->commit(pos, taps); };
    std::vector<float> logits;
    double t0 = now_s();
    eng.prefill(prompt, logits, commit);
    const double t_prompt = now_s() - t0;
    const bool want_top = !a.json.empty();
    std::vector<int> out{argmax(logits)};
    std::vector<std::vector<Top>> tops;
    if (want_top) tops.push_back(top_k(logits, std::max(1, a.top)));
    if (!a.quiet) { std::printf("%s", vocab.piece(out[0]).c_str()); std::fflush(stdout); }
    int P = int(prompt.size());
    const int W = a.spec_width;
    INK_CHECK(W >= 2 && W <= kDraftBlock, "--spec-width takes 2 to 8");
    std::vector<int> hist(kDraftBlock, 0), am;
    double t_draft = 0, t_verify = 0;
    int steps = 0;
    t0 = now_s();
    while (int(out.size()) < a.n && uint32_t(out.back()) != m.hp.eos) {
        const int anchor = out.back();
        double t1 = now_s();
        std::vector<int> d;
        if (a.draft_compare) {
            eng.draft(anchor, W, d);
            const std::vector<int> c = cdr->draft(anchor, P);
            int same = 0;
            while (same < W - 1 && c[same] == d[same]) ++same;
            ++agree[same];
            std::vector<float> gh;
            eng.draft_hidden(gh);
            const std::vector<float> & ch = cdr->last_hidden();
            std::string rows;
            for (int r = 0; r < kDraftBlock; ++r) {
                double e = 0, n2 = 0;
                for (int i = 0; i < kEmbd; ++i) {
                    const double x = gh[size_t(r) * kEmbd + i] - ch[size_t(r) * kEmbd + i];
                    e += x * x;
                    n2 += double(ch[size_t(r) * kEmbd + i]) * ch[size_t(r) * kEmbd + i];
                }
                char b[32];
                std::snprintf(b, sizeof b, " %.1e", std::sqrt(e / n2));
                rows += b;
            }
            std::fprintf(stderr, "draft step %d: same for %d; h rel err by row%s", steps, same, rows.c_str());
            if (same < W - 1) {
                const std::vector<float> & L = cdr->last_logits(same);
                std::fprintf(stderr, "; at %d the CPU's logits: its %d %.3f, the GPU's %d %.3f", same, c[same],
                             L[size_t(c[same])], d[same], L[size_t(d[same])]);
            }
            std::fprintf(stderr, "\n");
        } else if (cdr) {
            d = cdr->draft(anchor, P);
        } else {
            eng.draft(anchor, W, d);
        }
        t_draft += now_s() - t1;
        std::vector<int> block{anchor};
        block.insert(block.end(), d.begin(), d.begin() + (W - 1));
        d.resize(W - 1);
        t1 = now_s();
        eng.verify(block, am);
        t_verify += now_s() - t1;
        int k = 0;   // drafts accepted
        while (k < W - 1 && am[k] == d[k] && uint32_t(am[k]) != m.hp.eos) ++k;
        eng.accept(k + 1, commit);
        P += k + 1;
        ++hist[k];
        ++steps;
        for (int j = 0; j <= k && int(out.size()) < a.n; ++j) {
            out.push_back(am[j]);
            if (want_top) {
                const float * l = eng.verify_logits(j);
                tops.push_back(top_k(std::vector<float>(l, l + kVocab), std::max(1, a.top)));
            }
            if (!a.quiet) { std::printf("%s", vocab.piece(am[j]).c_str()); std::fflush(stdout); }
            if (uint32_t(am[j]) == m.hp.eos) break;
        }
    }
    const double t_gen = now_s() - t0;
    if (!a.quiet) std::printf("\n");
    int acc = 0;
    for (int k = 0; k < kDraftBlock; ++k) acc += k * hist[k];
    std::fprintf(stderr, "prompt %zu tokens in %.2f s (%.1f tok/s); generated %zu in %.2f s (%.1f tok/s)\n",
                 prompt.size(), t_prompt, prompt.size() / t_prompt, out.size(), t_gen,
                 out.size() > 1 ? (out.size() - 1) / t_gen : 0.0);
    std::fprintf(stderr, "speculative: %d steps, %.2f drafts accepted a step; drafting %.1f ms, verify %.1f ms a step\n",
                 steps, steps ? double(acc) / steps : 0.0, steps ? 1e3 * t_draft / steps : 0.0,
                 steps ? 1e3 * t_verify / steps : 0.0);
    std::fprintf(stderr, "accepted:");
    for (int k = 0; k < kDraftBlock; ++k) std::fprintf(stderr, " %d:%d", k, hist[k]);
    std::fprintf(stderr, "\n");
    if (a.draft_compare) {
        std::fprintf(stderr, "GPU and CPU drafts the same for the first k:");
        for (int k = 0; k < kDraftBlock; ++k) std::fprintf(stderr, " %d:%d", k, agree[k]);
        std::fprintf(stderr, "\n");
    }
    if (a.profile) eng.report();
    if (!a.json.empty()) {
        std::ofstream f(a.json);
        f << "{\"backend\":\"spec\",\"prompt\":[";
        for (size_t i = 0; i < prompt.size(); ++i) f << (i ? "," : "") << prompt[i];
        f << "],\"tokens\":[";
        for (size_t i = 0; i < out.size(); ++i) f << (i ? "," : "") << out[i];
        f << "],\"text\":\"" << json_escape(vocab.decode(out)) << "\",\"top\":[";
        for (size_t i = 0; i < tops.size(); ++i) {
            f << (i ? "," : "") << "[";
            for (size_t j = 0; j < tops[i].size(); ++j) f << (j ? "," : "") << "[" << tops[i][j].id << "," << tops[i][j].logprob << "]";
            f << "]";
        }
        f << "],\"prompt_s\":" << t_prompt << ",\"gen_s\":" << t_gen << "}\n";
    }
    return 0;
}

int main(int argc, char ** argv) {
    try {
        const Args a = parse(argc, argv);
        std::vector<int> prompt;
        if (!a.tokens.empty()) prompt = parse_tokens(a.tokens);
        if (!a.tokens_file.empty()) {
            std::ifstream f(a.tokens_file);
            std::stringstream ss;
            ss << f.rdbuf();
            prompt = parse_tokens(ss.str());
        }
        INK_CHECK(a.serve || !prompt.empty(), "no prompt tokens (--tokens or --tokens-file)");

        double t0 = now_s();
        Model m(a.model, a.off);
        if (a.serve) {
            ServeOptions o;
            o.ctx = a.ctx;
            o.draft = a.spec;
            o.width = a.spec_width;
            o.rewind = a.rewind;
            return run_serve(m, o);
        }
        Vocab vocab(m.file());
        std::fprintf(stderr, "model mapped in %.2f s, %zu tensors\n", now_s() - t0, m.file().tensors().size());

        if (a.check) return run_check(m, a, prompt);
        if (!a.draft.empty()) return run_draft_eval(m, a, prompt);
        if (!a.spec.empty()) return run_spec(m, a, vocab, prompt);
        if (a.check_prefill) return run_check_prefill(m, a, prompt);

        std::unique_ptr<ThreadPool> pool;
        std::unique_ptr<CpuRef> ref;
        std::unique_ptr<Engine> eng;
        t0 = now_s();
        if (a.backend == "cpu") {
            pool = std::make_unique<ThreadPool>();
            ref = std::make_unique<CpuRef>(m, a.ctx, *pool);
        } else {
            eng = std::make_unique<Engine>(m, a.ctx, a.profile);
        }
        std::fprintf(stderr, "%s backend ready in %.2f s\n", a.backend.c_str(), now_s() - t0);

        std::vector<float> logits;
        auto step = [&](int tok) { if (ref) ref->step(tok, logits); else eng->step(tok, logits); };

        // prompt
        t0 = now_s();
        if (eng && !a.serial) eng->prefill(prompt, logits);
        else for (size_t i = 0; i < prompt.size(); ++i) step(prompt[i]);
        const double t_prompt = now_s() - t0;

        std::vector<int> out;
        std::vector<std::vector<Top>> tops;
        t0 = now_s();
        // the GPU starts the next token as soon as the argmax is known; the top log-probabilities of the
        // previous logits are worked out while it runs (top_k breaks ties to the lower id, as argmax does)
        std::vector<float> prev;
        std::ofstream routes_out;
        if (!a.routes.empty()) routes_out.open(a.routes);
        for (int i = 0; i < a.n; ++i) {
            const int next = argmax(logits);
            out.push_back(next);
            if (!a.quiet) { std::printf("%s", vocab.piece(next).c_str()); std::fflush(stdout); }
            if (uint32_t(next) == m.hp.eos || i + 1 == a.n) { tops.push_back(top_k(logits, std::max(1, a.top))); break; }
            if (eng && !a.routes.empty()) {   // the traced step reads back every intermediate: slow, sync
                tops.push_back(top_k(logits, std::max(1, a.top)));
                std::string line;
                eng->step(next, logits, [&](const char * name, int vi, const float * d, int n) {
                    if (std::strcmp(name, "moe_ids") != 0) return;
                    for (int j = 0; j < n; ++j) line += std::to_string(vi) + ":" + std::to_string(int(d[j])) + " ";
                });
                routes_out << line << "\n";
            } else if (eng) {
                prev.swap(logits);
                eng->submit(next);
                tops.push_back(top_k(prev, std::max(1, a.top)));
                eng->wait(logits);
            } else {
                tops.push_back(top_k(logits, std::max(1, a.top)));
                step(next);
            }
        }
        const double t_gen = now_s() - t0;
        if (!a.quiet) std::printf("\n");
        std::fprintf(stderr, "prompt %zu tokens in %.2f s (%.1f tok/s); generated %zu in %.2f s (%.1f tok/s)\n",
                     prompt.size(), t_prompt, prompt.size() / t_prompt, out.size(), t_gen,
                     out.size() > 1 ? (out.size() - 1) / t_gen : 0.0);

        if (eng && a.profile) eng->report();
        if (!a.json.empty()) {
            std::ofstream f(a.json);
            f << "{\"backend\":\"" << a.backend << "\",\"prompt\":[";
            for (size_t i = 0; i < prompt.size(); ++i) f << (i ? "," : "") << prompt[i];
            f << "],\"tokens\":[";
            for (size_t i = 0; i < out.size(); ++i) f << (i ? "," : "") << out[i];
            f << "],\"text\":\"" << json_escape(vocab.decode(out)) << "\",\"top\":[";
            for (size_t i = 0; i < tops.size(); ++i) {
                f << (i ? "," : "") << "[";
                for (size_t j = 0; j < tops[i].size(); ++j) {
                    f << (j ? "," : "") << "[" << tops[i][j].id << "," << tops[i][j].logprob << "]";
                }
                f << "]";
            }
            f << "],\"prompt_s\":" << t_prompt << ",\"gen_s\":" << t_gen << "}\n";
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
