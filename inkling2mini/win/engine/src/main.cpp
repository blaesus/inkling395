// inkling: the command-line driver.
//
//   inkling --model M.gguf --tokens 1,2,3 [--n 32] [--backend gpu|cpu] [--top 5] [--json out.json] [--ctx 4096]
//   inkling --model M.gguf --check --tokens 1,2,3 [--n 4]      GPU against the CPU reference, op by op
//
// Greedy decoding. --json writes, per generated position, the chosen token and the top log-probabilities,
// for ref/compare.py to set beside llama.cpp's.
#include "common.h"
#include "cpu_ref.h"
#include "engine.h"
#include "model.h"
#include "vocab.h"

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>

using namespace ink;

namespace {

struct Args {
    std::string model, json, tokens, tokens_file, backend = "gpu";
    int n = 32, top = 5, ctx = 4096;
    bool check = false, quiet = false;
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
        else if (k == "--backend") a.backend = next();
        else if (k == "--check") a.check = true;
        else if (k == "--quiet") a.quiet = true;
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

} // namespace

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
        INK_CHECK(!prompt.empty(), "no prompt tokens (--tokens or --tokens-file)");

        double t0 = now_s();
        Model m(a.model);
        Vocab vocab(m.file());
        std::fprintf(stderr, "model mapped in %.2f s, %zu tensors\n", now_s() - t0, m.file().tensors().size());

        if (a.check) return run_check(m, a, prompt);

        std::unique_ptr<ThreadPool> pool;
        std::unique_ptr<CpuRef> ref;
        std::unique_ptr<Engine> eng;
        t0 = now_s();
        if (a.backend == "cpu") {
            pool = std::make_unique<ThreadPool>();
            ref = std::make_unique<CpuRef>(m, a.ctx, *pool);
        } else {
            eng = std::make_unique<Engine>(m, a.ctx);
        }
        std::fprintf(stderr, "%s backend ready in %.2f s\n", a.backend.c_str(), now_s() - t0);

        std::vector<float> logits;
        auto step = [&](int tok) { if (ref) ref->step(tok, logits); else eng->step(tok, logits); };

        // prompt
        t0 = now_s();
        for (size_t i = 0; i < prompt.size(); ++i) step(prompt[i]);
        const double t_prompt = now_s() - t0;

        std::vector<int> out;
        std::vector<std::vector<Top>> tops;
        t0 = now_s();
        for (int i = 0; i < a.n; ++i) {
            std::vector<Top> t = top_k(logits, std::max(1, a.top));
            tops.push_back(t);
            const int next = t[0].id;
            out.push_back(next);
            if (!a.quiet) { std::printf("%s", vocab.piece(next).c_str()); std::fflush(stdout); }
            if (uint32_t(next) == m.hp.eos || i + 1 == a.n) break;
            step(next);
        }
        const double t_gen = now_s() - t0;
        if (!a.quiet) std::printf("\n");
        std::fprintf(stderr, "prompt %zu tokens in %.2f s (%.1f tok/s); generated %zu in %.2f s (%.1f tok/s)\n",
                     prompt.size(), t_prompt, prompt.size() / t_prompt, out.size(), t_gen,
                     out.size() > 1 ? (out.size() - 1) / t_gen : 0.0);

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
