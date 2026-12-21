/* The Mistral 5 router with an expanded expert budget (--moe-expand) must
 * match a double-precision reference at every threshold: the plain top-K and
 * its weights, admitted candidates in rank order, unused slots -1 and 0, a
 * weight sum of routed_scale, and an exact active-route count. Captured in a
 * decode graph and replayed with new logits, it must equal the eager output. */
#include "ds4_gpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unistd.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static const uint32_t EXPERTS = 512, NATIVE = 10, BUDGET = 20, ROWS = 64;
static const float SCALE = 3.16f, START = 0.99f, END = 0.50f;
/* The device adds and rounds in float. A ranking or an admission closer than
 * this to a tie is not what the test is about. */
static const double AMBIGUOUS = 2e-5;
static uint32_t rng = 20261220u;
static float uniform(float lo, float hi) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return lo + (hi - lo) * (float)(rng >> 8) / 16777216.0f;
}

struct route { int32_t idx; float w; };
struct rule { uint32_t slots; float threshold, start, end; };
/* Router inputs of one pass: logits per token and the bias every token shares.
 * The same bias reaches the device through the model map. */
static std::vector<float> g_bias(EXPERTS);
struct problem {
    std::vector<float> logits;   /* [ROWS * EXPERTS] */
    bool bias_logit;
};

static double score_of(const problem &p, uint32_t t, uint32_t e) {
    const double lv = p.logits[(size_t)t * EXPERTS + e];
    return (p.bias_logit ? lv : 1.0 / (1.0 + std::exp(-lv))) + g_bias[e];
}

/* The top n experts with the router's tie rule: the lower index first. */
static std::vector<uint32_t> ranked(const problem &p, uint32_t t, uint32_t n) {
    std::vector<uint32_t> order(EXPERTS);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const double sa = score_of(p, t, a), sb = score_of(p, t, b);
        return sa != sb ? sa > sb : a < b;
    });
    order.resize(n);
    return order;
}

/* The kernel's factor for the expert added at `rank`: linear from start at
 * rank K to end at the last slot. A single added slot takes the start. */
static double decay_of(uint32_t rank, const rule &r) {
    if (rank == NATIVE || r.slots == NATIVE + 1u) return r.start;
    if (rank + 1u == r.slots) return r.end;
    return r.start + (r.end - r.start) * (double)(rank - NATIVE) / (double)(r.slots - NATIVE - 1u);
}

/* One token's routes. `solid` is false when the device could round a ranking
 * or an admission either way; such a token is still counted, not compared. */
static std::vector<route> reference(const problem &p, uint32_t t, const rule &r, bool &solid) {
    const std::vector<uint32_t> order = ranked(p, t, r.slots + 1u);
    std::vector<double> score(r.slots + 1u), ls(r.slots);
    for (uint32_t k = 0; k <= r.slots; k++) {
        score[k] = score_of(p, t, order[k]);
        if (k == r.slots) break;
        const double x = p.logits[(size_t)t * EXPERTS + order[k]];
        ls[k] = x >= 0.0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
    }
    /* Including the first expert that is not ranked in. */
    solid = true;
    for (uint32_t k = 0; k < r.slots; k++) solid = solid && score[k] - score[k + 1u] > AMBIGUOUS;
    /* The candidates are ranked, so admission stops at the first miss. */
    const double limit = score[NATIVE - 1u] * r.threshold;
    for (uint32_t k = NATIVE; k < r.slots; k++) solid = solid && std::fabs(score[k] - limit) > AMBIGUOUS;
    uint32_t n = NATIVE;
    while (n < r.slots && score[n] > limit) n++;

    /* The core keeps its native normalization. */
    const double mx = *std::max_element(ls.begin(), ls.begin() + NATIVE);
    std::vector<double> raw(n);
    for (uint32_t k = 0; k < n; k++) {
        raw[k] = k < NATIVE ? std::exp(ls[k] - mx) : std::exp(std::min(ls[k] - mx, 80.0)) * decay_of(k, r);
    }
    const double denom = std::accumulate(raw.begin(), raw.end(), 0.0);
    std::vector<route> out(r.slots);
    for (uint32_t k = 0; k < r.slots; k++) {
        out[k] = k < n ? route{(int32_t)order[k], (float)(raw[k] * SCALE / denom)} : route{-1, 0.0f};
    }
    return out;
}

static problem make_problem(bool bias_logit) {
    problem p;
    p.bias_logit = bias_logit;
    p.logits.resize((size_t)ROWS * EXPERTS);
    for (float &x : p.logits) x = uniform(-6.0f, 6.0f);
    return p;
}

struct device {
    ds4_gpu_tensor *logits, *idx, *w, *used;
    int fd = -1;
};

static int launch(device &d, const problem &p, const rule &r, bool count) {
    return ds4_gpu_m5_moe_router_tensor(d.idx, d.w, d.logits, g_bias.data(), g_bias.size() * sizeof(float), 0,
                                        ROWS, EXPERTS, NATIVE, r.slots, p.bias_logit, SCALE,
                                        r.threshold, r.start, r.end, count ? d.used : NULL);
}

/* Overwrites every slot with stale bytes first. */
static std::vector<route> run(device &d, const problem &p, const rule &r, bool count) {
    CHECK(ds4_gpu_tensor_write(d.logits, 0, p.logits.data(), p.logits.size() * sizeof(float)));
    const uint64_t bytes = (uint64_t)ROWS * r.slots * 4, stale_bytes = (uint64_t)ROWS * BUDGET * 4;
    const std::vector<uint8_t> stale((size_t)stale_bytes, 0xa5);
    CHECK(ds4_gpu_tensor_write(d.idx, 0, stale.data(), stale.size()));
    CHECK(ds4_gpu_tensor_write(d.w, 0, stale.data(), stale.size()));
    CHECK(launch(d, p, r, count) == 1);
    CHECK(ds4_gpu_synchronize());
    std::vector<int32_t> idx((size_t)ROWS * r.slots);
    std::vector<float> w((size_t)ROWS * r.slots);
    CHECK(ds4_gpu_tensor_read(d.idx, 0, idx.data(), bytes));
    CHECK(ds4_gpu_tensor_read(d.w, 0, w.data(), bytes));
    std::vector<route> out(idx.size());
    for (size_t i = 0; i < out.size(); i++) out[i] = route{idx[i], w[i]};
    return out;
}

static uint64_t counter(device &d) {
    uint64_t v = 0;
    CHECK(ds4_gpu_tensor_read(d.used, 0, &v, sizeof(v)));
    return v;
}

/* Every slot of every token against the reference. */
static void compare(const char *what, device &d, const problem &p, const rule &r) {
    const uint64_t before = counter(d);
    const std::vector<route> got = run(d, p, r, true);
    uint64_t used = 0;
    uint32_t solid = 0, expanded = 0;
    double worst = 0.0;
    for (uint32_t t = 0; t < ROWS; t++) {
        const route *g = &got[(size_t)t * r.slots];
        uint32_t n = 0;
        while (n < r.slots && g[n].idx >= 0) { CHECK(g[n].idx < (int32_t)EXPERTS); n++; }
        used += n;
        for (uint32_t k = n; k < r.slots; k++) CHECK(g[k].idx == -1 && g[k].w == 0.0f);
        expanded += n > NATIVE;
        bool ok = true;
        const std::vector<route> want = reference(p, t, r, ok);
        if (!ok) continue;
        solid++;
        const uint32_t want_n = (uint32_t)std::count_if(want.begin(), want.end(), [](const route &x) { return x.idx >= 0; });
        CHECK(n == want_n);
        double sum = 0.0;
        for (uint32_t k = 0; k < r.slots; k++) {
            CHECK(g[k].idx == want[k].idx);
            if (want[k].idx < 0) continue;
            worst = std::max(worst, std::fabs((double)g[k].w - want[k].w) / std::max((double)want[k].w, 1e-6));
            sum += g[k].w;
        }
        CHECK(std::fabs(sum - SCALE) < 1e-4 * SCALE);
    }
    CHECK(solid >= ROWS / 2);
    CHECK(worst < 1e-4);
    CHECK(counter(d) == before + used);
    printf("moe expand router: %s, bias in %s space: %u/%u tokens compared, %u with added experts, "
           "weight error %.1e, %u routes counted\n",
           what, p.bias_logit ? "logit" : "score", solid, ROWS, expanded, worst, (unsigned)used);
}

int main(int argc, char **argv) {
    (void)argv;
    CHECK(argc == 1);
    CHECK(setenv("DS4_CUDA_DECODE_GRAPHS", "1", 1) == 0);
    CHECK(ds4_gpu_init());
    device d;
    for (float &x : g_bias) x = uniform(-0.05f, 0.05f);
    /* The bias reaches the device from a model file, as in the engine. */
    const uint64_t span = g_bias.size() * sizeof(float), span_off = 0;
    CHECK(ds4_gpu_set_model_map_spans(g_bias.data(), span, &span_off, &span, 1, 0));
    char path[] = "/tmp/ds4-m5-moe-expand-XXXXXX";
    d.fd = mkstemp(path);
    CHECK(d.fd >= 0);
    FILE *file = fdopen(dup(d.fd), "wb");
    CHECK(file && fwrite(g_bias.data(), 1, span, file) == span);
    CHECK(fclose(file) == 0 && unlink(path) == 0);
    CHECK(ds4_gpu_set_model_fd_for_map(d.fd, g_bias.data()));
    d.logits = ds4_gpu_tensor_alloc((uint64_t)ROWS * EXPERTS * sizeof(float));
    d.idx = ds4_gpu_tensor_alloc((uint64_t)ROWS * BUDGET * 4);
    d.w = ds4_gpu_tensor_alloc((uint64_t)ROWS * BUDGET * 4);
    d.used = ds4_gpu_tensor_alloc(8);
    CHECK(d.logits && d.idx && d.w && d.used);

    for (int space = 0; space < 2; space++) {
        const problem p = make_problem(space != 0);
        CHECK(ds4_gpu_tensor_fill_f32(d.used, 0.0f, 2));
        compare("native top-K", d, p, {NATIVE, 0.0f, START, END});

        /* Nothing scores above its own threshold: the first K routes and
         * weights must equal the plain router bit for bit. */
        const rule none = {BUDGET, 1.0f, START, END};
        const std::vector<route> plain = run(d, p, {NATIVE, 0.0f, START, END}, false);
        const std::vector<route> same = run(d, p, none, false);
        for (uint32_t t = 0; t < ROWS; t++) {
            for (uint32_t k = 0; k < BUDGET; k++) {
                const route g = same[(size_t)t * BUDGET + k];
                if (k < NATIVE) {
                    CHECK(g.idx == plain[(size_t)t * NATIVE + k].idx && g.w == plain[(size_t)t * NATIVE + k].w);
                } else {
                    CHECK(g.idx == -1 && g.w == 0.0f);
                }
            }
        }
        compare("threshold 1.0, nothing admitted", d, p, none);
        for (const float threshold : {0.99f, 0.90f, 0.70f, 0.30f, 0.0f}) {
            compare("expanded", d, p, {BUDGET, threshold, START, END});
        }
        compare("budget K+1, the added slot takes the start factor", d, p, {NATIVE + 1u, 0.0f, START, END});
        compare("constant decay", d, p, {BUDGET, 0.5f, 0.80f, 0.80f});

        /* A prediction passes no counter and routes like a counted call. */
        const rule r = {BUDGET, 0.90f, START, END};
        const uint64_t before = counter(d);
        const std::vector<route> predicted = run(d, p, r, false);
        CHECK(counter(d) == before);
        const std::vector<route> counted = run(d, p, r, true);
        CHECK(std::memcmp(predicted.data(), counted.data(), predicted.size() * sizeof(route)) == 0);
        CHECK(counter(d) > before);

        /* Decode-graph capture and replay. Every round must route like an
         * eager pass and count its routes once. */
        if (ds4_gpu_decode_graphs_supported()) {
            ds4_decode_graph_key key = {};
            key.il = 63; key.island = 2; key.variant = 130; key.cur_hc = d.logits;   /* valid, unused island */
            const problem q = make_problem(space != 0);
            CHECK(ds4_gpu_tensor_fill_f32(d.used, 0.0f, 2));
            const std::vector<route> want = run(d, q, r, true);
            const uint64_t routes = counter(d);
            CHECK(routes > (uint64_t)ROWS * NATIVE);   /* the expansion is exercised */
            unsigned captures = 0, replays = 0;
            for (unsigned round = 0; round < 6; round++) {
                const int graph = ds4_gpu_decode_graph_begin(&key);
                CHECK(graph == (round == 0 ? -1 : round == 1 ? 0 : 1));
                if (graph == 1) {
                    replays++;
                } else {
                    CHECK(launch(d, q, r, true) == 1);
                    if (graph == 0) { CHECK(ds4_gpu_decode_graph_end(&key) == 0); captures++; }
                }
                CHECK(ds4_gpu_synchronize());
                std::vector<int32_t> idx((size_t)ROWS * BUDGET);
                std::vector<float> w((size_t)ROWS * BUDGET);
                CHECK(ds4_gpu_tensor_read(d.idx, 0, idx.data(), idx.size() * 4));
                CHECK(ds4_gpu_tensor_read(d.w, 0, w.data(), w.size() * 4));
                for (size_t i = 0; i < idx.size(); i++) CHECK(idx[i] == want[i].idx && w[i] == want[i].w);
                /* One eager pass, then one execution per round. */
                CHECK(counter(d) == routes * (round + 2u));
            }
            CHECK(captures == 1 && replays == 4);
            ds4_gpu_decode_graphs_invalidate();
            printf("moe expand router: bias in %s space: captured in a decode graph, 4 replays equal eager\n",
                   space ? "logit" : "score");
        } else {
            printf("moe expand router: SKIP decode graphs: not supported here\n");
        }
    }

    ds4_gpu_tensor_free(d.logits); ds4_gpu_tensor_free(d.idx); ds4_gpu_tensor_free(d.w); ds4_gpu_tensor_free(d.used);
    ds4_gpu_cleanup();
    close(d.fd);
    printf("moe expand router: PASS\n");
    return 0;
}
