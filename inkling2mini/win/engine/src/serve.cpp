// inkling --serve: the engine as a long-running process for a front-end (front/inkfront.py), one request at a
// time, token ids in and out as JSON lines on stdin / stdout (logs go to stderr).
//
// in:  {"op":"generate","id":N,"tokens":[...],"max_tokens":M,"stop":[ids],"temperature":T,"top_p":P,"top_k":K,
//       "seed":S,"spec":true}
//      {"op":"cancel","id":N}
// out: {"event":"ready","ctx":C,"draft":true|false,"rewind":R}             once, at start
//      {"id":N,"event":"prompt","prompt":n,"cached":c,"prefill_s":x}       the prompt is in
//      {"id":N,"event":"tokens","t":[...]}                                each decode step's new tokens
//      {"id":N,"event":"done","reason":"stop|length|cancel","gen":g,"decode_s":y,"steps":s,"drafted":d,"accepted":a}
//      {"id":N,"event":"error","message":"..."}
//
// One conversation is cached: the tokens in the KV caches, and snapshots of the state beside them (Engine::
// snapshot) at every 512 prompt positions, before a prompt's last token, and every 256 generated tokens. A request that shares a prefix with
// it goes back to the latest snapshot inside that prefix that can still be restored, and runs only the rest.
//
// Decoding: the drafter proposes and a verify pass checks (Engine::draft / verify / accept), when it is loaded and
// the request allows. Greedy at temperature 0. Otherwise speculative sampling, exact for the target's distribution:
// the draft d is accepted with probability p(d), and on a rejection the token is drawn from p with d taken out
// (the drafter's proposal is a point mass, so that is the residual max(0, p - q)).
#include "serve.h"
#include "draft.h"
#include "engine.h"
#include "json.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace ink {
namespace {

void emit(const std::string & line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string esc(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += char(c);
    }
    return o;
}

struct Request {
    long long id = 0;
    std::vector<int> tokens, stop;
    int max_tokens = 256;
    double temperature = 0, top_p = 1;
    int top_k = 0;
    uint64_t seed = 0;
    bool has_seed = false, spec = true;
};

// the sampling distribution of one row of logits: the tokens kept by top-k / top-p and their probabilities
struct Dist {
    std::vector<int> ids;
    std::vector<double> p;
    double prob(int t) const {
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == t) return p[i];
        return 0;
    }
};

int argmax(const float * l) {
    int b = 0;
    for (int i = 1; i < kVocab; ++i) if (l[i] > l[b]) b = i;
    return b;
}

Dist make_dist(const float * l, const Request & r) {
    Dist d;
    const double T = r.temperature;
    float mx = l[0];
    for (int i = 1; i < kVocab; ++i) mx = std::max(mx, l[i]);
    // candidates: everything within 30 nats (at temperature T) of the best, which loses nothing measurable
    const float floor_ = mx - float(30.0 * T);
    std::vector<std::pair<float, int>> c;
    for (int i = 0; i < kVocab; ++i) if (l[i] >= floor_) c.push_back({l[i], i});
    std::sort(c.begin(), c.end(), [](auto & a, auto & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    if (r.top_k > 0 && int(c.size()) > r.top_k) c.resize(size_t(r.top_k));
    std::vector<double> p(c.size());
    double s = 0;
    for (size_t i = 0; i < c.size(); ++i) s += p[i] = std::exp((double(c[i].first) - mx) / T);
    size_t keep = c.size();
    if (r.top_p < 1) {
        double acc = 0;
        for (size_t i = 0; i < c.size(); ++i) {
            acc += p[i] / s;
            if (acc >= r.top_p) { keep = i + 1; break; }
        }
    }
    double s2 = 0;
    for (size_t i = 0; i < keep; ++i) s2 += p[i];
    for (size_t i = 0; i < keep; ++i) { d.ids.push_back(c[i].second); d.p.push_back(p[i] / s2); }
    return d;
}

// a draw from d, leaving out `skip` (-1: none)
int sample(const Dist & d, std::mt19937_64 & rng, int skip = -1) {
    double tot = 0;
    for (size_t i = 0; i < d.ids.size(); ++i) if (d.ids[i] != skip) tot += d.p[i];
    if (tot <= 0) return d.ids.empty() ? 0 : d.ids[0];
    double u = std::uniform_real_distribution<double>(0, tot)(rng);
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == skip) continue;
        if ((u -= d.p[i]) <= 0) return d.ids[i];
    }
    for (size_t i = d.ids.size(); i-- > 0;) if (d.ids[i] != skip) return d.ids[i];
    return d.ids[0];
}

class Server {
public:
    Server(Engine & e, int width) : eng_(e), width_(width) {}

    void run() {
        std::thread reader([this] { read_loop(); });
        reader.detach();
        for (;;) {
            Request r;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return !queue_.empty() || eof_; });
                if (queue_.empty()) return;
                r = std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                generate(r);
            } catch (const std::exception & ex) {
                emit("{\"id\":" + std::to_string(r.id) + ",\"event\":\"error\",\"message\":\"" + esc(ex.what()) + "\"}");
                std::fprintf(stderr, "serve: request %lld failed: %s; the cache starts over\n", r.id, ex.what());
                eng_.reset();
                kv_.clear();
                snaps_.clear();
            }
        }
    }

private:
    Engine & eng_;
    int width_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Request> queue_;
    bool eof_ = false;
    std::atomic<long long> cancel_{-1};
    std::vector<int> kv_;                  // the tokens at positions 0 .. position() - 1
    std::vector<Engine::Snapshot> snaps_;  // by position, rising

    void read_loop() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            try {
                const Json j = Json::parse(line);
                const std::string op = j["op"].string();
                if (op == "cancel") { cancel_ = j["id"].integer(); continue; }
                INK_CHECK(op == "generate", "serve: unknown op " + op);
                Request r;
                r.id = j["id"].integer();
                for (const Json & t : j["tokens"].arr) r.tokens.push_back(int(t.integer()));
                if (j.has("stop")) for (const Json & t : j["stop"].arr) r.stop.push_back(int(t.integer()));
                if (j.has("max_tokens")) r.max_tokens = int(j["max_tokens"].integer());
                if (j.has("temperature")) r.temperature = j["temperature"].number();
                if (j.has("top_p")) r.top_p = j["top_p"].number();
                if (j.has("top_k")) r.top_k = int(j["top_k"].integer());
                if (j.has("seed") && j["seed"].kind == Json::Num) { r.seed = uint64_t(j["seed"].integer()); r.has_seed = true; }
                if (j.has("spec")) r.spec = j["spec"].boolean();
                std::lock_guard<std::mutex> lk(mu_);
                queue_.push_back(std::move(r));
                cv_.notify_one();
            } catch (const std::exception & ex) {
                emit(std::string("{\"event\":\"error\",\"message\":\"") + esc(ex.what()) + "\"}");
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        eof_ = true;
        cv_.notify_one();
    }

    void push_snapshot() {
        Engine::Snapshot s;
        eng_.snapshot(s);
        if (!snaps_.empty() && snaps_.back().pos == s.pos) snaps_.back() = std::move(s);
        else snaps_.push_back(std::move(s));
        // the ones the rings can no longer restore go; keep at most 64 (3.8 MB each)
        while (!snaps_.empty() && !eng_.can_restore(snaps_.front())) snaps_.erase(snaps_.begin());
        while (snaps_.size() > 64) snaps_.erase(snaps_.begin());
    }

    // go back to a state whose tokens are a prefix of r.tokens, leaving at least one token to run
    void reuse_prefix(const std::vector<int> & T) {
        size_t L = 0;
        while (L < kv_.size() && L < T.size() && kv_[L] == T[L]) ++L;
        const size_t target = std::min(L, T.size() - 1);
        if (target == kv_.size()) return;   // the cache is a prefix: carry on from it
        for (size_t i = snaps_.size(); i-- > 0;) {
            if (size_t(snaps_[i].pos) <= target && eng_.can_restore(snaps_[i])) {
                eng_.restore(snaps_[i]);
                kv_.resize(size_t(snaps_[i].pos));
                snaps_.resize(i + 1);
                return;
            }
        }
        eng_.reset();
        kv_.clear();
        snaps_.clear();
    }

    void generate(const Request & r) {
        const std::string head = "{\"id\":" + std::to_string(r.id) + ",";
        INK_CHECK(!r.tokens.empty(), "serve: empty prompt");
        for (int t : r.tokens) INK_CHECK(t >= 0 && t < kVocab, "serve: token id out of range");
        const int ctx = eng_.max_context();
        INK_CHECK(int(r.tokens.size()) + 16 <= ctx, "serve: the prompt (" + std::to_string(r.tokens.size()) +
                  " tokens) does not fit the context (" + std::to_string(ctx) + ")");
        const int max_tokens = std::max(1, std::min(r.max_tokens, ctx - 16 - int(r.tokens.size())));
        std::mt19937_64 rng(r.has_seed ? r.seed : std::random_device{}());

        // the prompt in pieces that end at every multiple of 512 positions and one before its last token, each
        // followed by a snapshot, so that a later prompt sharing any of it (the same system prompt, or this very
        // prompt again) can go back there
        double t0 = now_s();
        reuse_prefix(r.tokens);
        const int cached = eng_.position();
        std::vector<float> logits;
        const size_t last = r.tokens.size() - 1;
        for (size_t at = size_t(cached); at < r.tokens.size();) {
            size_t end = (at / 512 + 1) * 512;
            if (at < last) end = std::min(end, last);
            end = std::min(end, r.tokens.size());
            const size_t n = end - at;
            const std::vector<int> piece(r.tokens.begin() + long(at), r.tokens.begin() + long(at + n));
            eng_.prefill(piece, logits);
            kv_.insert(kv_.end(), piece.begin(), piece.end());
            at += n;
            push_snapshot();
        }
        char buf[256];
        std::snprintf(buf, sizeof buf, "\"event\":\"prompt\",\"prompt\":%zu,\"cached\":%d,\"prefill_s\":%.3f}",
                      r.tokens.size(), cached, now_s() - t0);
        emit(head + buf);

        const bool greedy = r.temperature <= 0;
        auto pick = [&](const float * l) { return greedy ? argmax(l) : sample(make_dist(l, r), rng); };
        auto is_stop = [&](int t) { return std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end(); };

        t0 = now_s();
        int gen = 0, steps = 0, drafted = 0, accepted = 0, since_snap = 0;
        std::string reason = "length";
        int anchor = pick(logits.data());
        std::vector<int> fresh{anchor};   // this step's tokens to send
        bool done = is_stop(anchor);
        if (done) { reason = "stop"; fresh.clear(); }
        gen = done ? 0 : 1;
        const bool use_spec = r.spec && eng_.has_draft();
        std::vector<int> d, am;
        while (!done) {
            if (!fresh.empty()) {
                std::string s = head + "\"event\":\"tokens\",\"t\":[";
                for (size_t i = 0; i < fresh.size(); ++i) s += (i ? "," : "") + std::to_string(fresh[i]);
                emit(s + "]}");
                fresh.clear();
            }
            if (gen >= max_tokens) break;
            if (cancel_ == r.id) { reason = "cancel"; break; }
            ++steps;
            const int left = max_tokens - gen;
            const int W = std::min(width_, left + 1);
            if (use_spec && W >= 2 && eng_.position() + kDraftBlock <= ctx) {
                eng_.draft(anchor, W, d);
                std::vector<int> block{anchor};
                block.insert(block.end(), d.begin(), d.begin() + (W - 1));
                eng_.verify(block, am);
                int k = 0, next;
                if (greedy) {
                    while (k < W - 1 && d[size_t(k)] == am[size_t(k)]) ++k;
                    next = am[size_t(k)];
                } else {
                    next = -1;
                    for (; k < W - 1; ++k) {
                        const Dist p = make_dist(eng_.verify_logits(k), r);
                        if (std::uniform_real_distribution<double>(0, 1)(rng) < p.prob(d[size_t(k)])) continue;
                        next = sample(p, rng, d[size_t(k)]);
                        break;
                    }
                    if (next < 0) next = sample(make_dist(eng_.verify_logits(W - 1), r), rng);
                }
                eng_.accept(k + 1);
                kv_.insert(kv_.end(), block.begin(), block.begin() + (k + 1));
                drafted += W - 1;
                accepted += k;
                since_snap += k + 1;
                for (int i = 0; i < k && !done; ++i) {
                    fresh.push_back(d[size_t(i)]);
                    if (is_stop(d[size_t(i)])) { done = true; reason = "stop"; fresh.pop_back(); }
                    else if (++gen >= max_tokens) done = true;
                }
                if (done) break;
                anchor = next;
            } else {
                eng_.step(anchor, logits);
                kv_.push_back(anchor);
                ++since_snap;
                anchor = pick(logits.data());
            }
            if (is_stop(anchor)) { done = true; reason = "stop"; }
            else { fresh.push_back(anchor); ++gen; }
            if (since_snap >= 256) { push_snapshot(); since_snap = 0; }
        }
        if (!fresh.empty()) {
            std::string s = head + "\"event\":\"tokens\",\"t\":[";
            for (size_t i = 0; i < fresh.size(); ++i) s += (i ? "," : "") + std::to_string(fresh[i]);
            emit(s + "]}");
        }
        push_snapshot();
        std::snprintf(buf, sizeof buf,
                      "\"event\":\"done\",\"reason\":\"%s\",\"gen\":%d,\"decode_s\":%.3f,\"steps\":%d,\"drafted\":%d,"
                      "\"accepted\":%d}", reason.c_str(), gen, now_s() - t0, steps,
                      drafted, accepted);
        emit(head + buf);
        std::fprintf(stderr, "serve: request %lld: %zu prompt tokens (%d cached), %s after %d steps\n", r.id,
                     r.tokens.size(), cached, reason.c_str(), steps);
    }
};

} // namespace

int run_serve(const Model & m, const ServeOptions & o) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    Engine eng(m, o.ctx, false, o.draft, o.rewind);
    char buf[160];
    std::snprintf(buf, sizeof buf, "{\"event\":\"ready\",\"ctx\":%d,\"draft\":%s,\"rewind\":%d}", o.ctx,
                  eng.has_draft() ? "true" : "false", o.rewind);
    emit(buf);
    Server(eng, o.width).run();
    return 0;
}

} // namespace ink
