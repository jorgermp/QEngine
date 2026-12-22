// What each card holds of the Mistral 5 weights (cards.h), the places that follow from it, the exchanges' indices and sums (kernels/exchange_ar.cuh), the
// K/V pages and the state of the split (kv_split.h, kv_pool.h), and the checkpoint check before CUDA (load_pre.h) through the shared loader on a synthetic
// checkpoint. No cards, no CUDA: the engine's own headers with the CUDA names below, as tests/mistral5_layout_unit.cpp. Build (or ctest mistral5_cards_{3,2,4}c_unit):
//   g++ -std=c++20 -O2 -w -I src -DM5_NG=4 tests/mistral5_cards_unit.cpp src/common/load_safetensors.cpp -o /tmp/m5cards && /tmp/m5cards
// 1. The pattern and the split tables: every expert row, query head, router row, latent and head row has exactly one card; the 0 arrays are the prefix sums.
// 2. card_of, router_card and gather_at: the words of the router gather cover every router row and latent column once, in the bounds of GW.
// 3. Decay and beta of a GDP mixer: db_concat gives the rows Delta and k_pf_prep read, and the loader's packer (k_pack) keeps them in order, one run of 4 GHC rows.
// 4. Exchanges: ex_at, peer, from_of, ex_tag, ar_tag, the f24 / u24 words and the all-reduce's sum in card order; MergeS's four-way merge against exact arithmetic.
// 5. K/V: kv_turn, kv_held, kv_place, kv_pos at the block, round and page bounds; the pages of a recurrent state hold every GDP layer and fit the pool's page.
// 6. The checkpoint: for_each_model_tensor names every tensor of the synthetic checkpoint, shard by shard; model_preflight passes and names the missing or wrong one.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
using std::min; using std::max;
typedef unsigned long long u64; typedef unsigned short bf16;
#define DI inline
#define HD
#define __global__
#define __shared__ static
#define __grid_constant__
#define __launch_bounds__(...)
struct D3 { int x = 0, y = 0; };
static D3 blockIdx, blockDim, threadIdx;
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct __half { unsigned short v; };
static unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
static int __float2int_rn(float f) { return (int)lrintf(f); }
float rsqrtf(float f) { return 1.f / sqrtf(f); }
static uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
static float2 make_float2(float x, float y) { return {x, y}; }
static float3 make_float3(float x, float y, float z) { return {x, y, z}; }
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
template <class T> static T __ldcs(const T* p) { return *p; }
static void __syncthreads() {}
static void __syncwarp() {}
static void __threadfence() {}
static void __trap() {}
static float __shfl_xor_sync(unsigned, float v, int) { return v; }
static int __shfl_xor_sync(unsigned, int v, int) { return v; }
static unsigned __ballot_sync(unsigned, bool b) { return b; }
static int __popc(unsigned v) { return __builtin_popcount(v); }
static unsigned __byte_perm(unsigned a, unsigned, unsigned) { return a; }
static __half __float2half_rn(float) { return {}; }
static unsigned atomicAdd(unsigned*, unsigned) { return 0; }
static unsigned atomicCAS(unsigned*, unsigned, unsigned) { return 0; }
static unsigned atomicExch(unsigned*, unsigned) { return 0; }
static const bf16* g_img = nullptr;                       // Begin names it; never run here
static const bf16* emb_row(const bf16* e, int) { return e; }
#include "models/mistral5/engine.h"       // kv_split.h, cards.h, load_pre.h
#include "models/mistral5/sample_rule.h"   // SmpRow, named by step_jobs.cuh
#include "models/mistral5/kv_plan.h"
#include "models/mistral5/kv_pool.h"
using namespace m5;
enum { I8 = 0, F8 = 1, F4 = 2, BF = 3 };                 // as in kernels.cuh
enum { E_RAW = 0, E_CONV = 1, E_ACT = 2 };
enum { IN_RAW = 0, IN_RMS = 1, IN_LN = 2, IN_HEAD = 3 };
constexpr int RS = 3088, SSS = NG == 2 ? 256 : 128, ISS = 16, NPS = 8, RREC = 16 * ARV;   // as kernels.cuh
constexpr u64 SBYTES = (u64)GHC * GV * GK * 4, RBYTES = (u64)HRING * NCONV * 4;   // of a GDP layer's state and ring of raw projections, as step_pool.cuh
#include "models/mistral5/kernels/format.cuh"
#include "models/mistral5/kernels/step_jobs.cuh"
#include "models/mistral5/kernels/step_gemv.cuh"
#include "models/mistral5/kernels/step_gemv_col.cuh"
#include "models/mistral5/kernels/load_pack.cuh"
#include "models/mistral5/kernels/hc.cuh"
#include "models/mistral5/kernels/exchange_ar.cuh"     // NSL, GW, RB0..RBT, Ex, ex_tag, ex_send, ex_recv, poll2 / poll3, Ar (f24, u24)

static long bad = 0, ok = 0;
static void chk(bool c, const char* w) { static std::map<std::string, int> seen; if (c) ok++; else if (bad++, seen[w]++ < 3) printf("MISMATCH %s\n", w); }
static void part(const char* name) { static long o = 0, b = 0; printf("%s: ok %ld bad %ld\n", name, ok - o, bad - b); o = ok, b = bad; }
template <class F> static void all(u64 n, int T, F f) { blockDim.x = T; for (u64 i = 0; i < (n + T - 1) / T; i++) for (int t = 0; t < T; t++) blockIdx.x = (int)i, threadIdx.x = t, f(); }
static std::mt19937 rng(11);

// ---- 1. the pattern and the tables
static void tables() {
    const auto blocks = make_blocks();
    int m = 0, s = 0, e = 0, d = 0;
    for (const Block& b : blocks) {
        m += !b.mqa, s += b.mqa;
        chk(b.ffn == 'E' || b.ffn == '-' || b.ffn == 0, "block: ffn");
        if (b.ffn == 'E') e++; else if (b.ffn == '-') d++;
        if (b.ffn == '-') chk(b.F != b.L, "a dense FFN's tensors under its own index");   // under the index of the '-'
        else if (b.ffn == 'E') chk(b.F == b.L, "MoE under its mixer's index");              // under the index of its mixer
    }
    chk(blocks.size() == 40 && m == GDP_LAYERS && GDP_LAYERS == 32 && s == 8 && e == 28 && d == 4 && e + d + 8 == 40, "40 blocks: 32 GDP, 8 MQA; 28 MoE, 4 dense, 8 without an FFN");
    chk(GDP_LAYERS <= SPG * SLY && SLY * SBYTES + SLY * RBYTES <= kv_pr(true) * 9 * (528 + 132), "a recurrent state's pages hold every GDP layer, and fit a page of 9 layers of K/V (10 with the MTP layer)");
    chk(SLY * SBYTES + SLY * RBYTES <= kv_pr(true) * 10 * (528 + 132), "... and a page of 10 layers");
    int sum = 0;
    for (int g = 0; g < NG; g++) {
        chk(ER0[g] == sum, "ER0: prefix sums"); sum += ER[g];
    }
    chk(sum == 4096, "expert rows: 4,096");
    sum = 0; for (int g = 0; g < NG; g++) { chk(ER0[g] == sum, "ER0 (again)"); sum += ER[g]; } chk(sum == 4096, "expert rows (again)");
    sum = 0; for (int g = 0; g < NG; g++) { chk(NHQ0[g] == sum, "NHQ0: prefix sums"); sum += NHQ[g]; } chk(sum == 16, "query heads: 16");
    sum = 0; for (int g = 0; g < NG; g++) { chk(RTR0[g] == sum, "RTR0: prefix sums"); sum += RTR[g]; } chk(sum == 512, "router rows: 512");
    chk(LATR * NG == LAT && LATR_C == LATR || NG == 3, "latent columns: 768 over the cards");
    sum = 0; for (int g = 0; g < NG; g++) { chk(VR0[g] == sum, "VR0: prefix sums"); sum += VR[g]; } chk(sum == VOCAB, "head rows: 262,144");
    chk(EPC * 32 >= ER[0] && EPC * 32 - 32 < ER[0], "EPC: pieces of 32 expert rows");
    if constexpr (NG == 4) {
        for (int g = 0; g < NG; g++) chk(ER[g] == 1024 && NHQ[g] == 4 && RTR[g] == 128 && VR[g] == 65536, "4 cards: 1024 expert rows, 4 heads, 128 router rows, 65,536 head rows, every card");
        chk(LATR == 192 && EPC == 32 && GHC == 6, "4 cards: 192 latents, 32 expert pieces, 6 GDP heads");
    }
    part("1. pattern and tables");
}

// ---- 2. card_of, router_card, gather_at and GW
static void places() {
    for (int g = 0; g < NG; g++) {
        for (int i = VR0[g]; i < VR0[g] + VR[g]; i += VR[g] / 97) chk(card_of(i) == g, "card_of: the card of a head row");
        chk(card_of(VR0[g]) == g && card_of(VR0[g] + VR[g] - 1) == g, "card_of: first and last row of a card");
        chk(router_card(RTR0[g]) == g && router_card(RTR0[g] + RTR[g] - 1) == g, "router_card: first and last expert of a card");
        for (int e = RTR0[g]; e < RTR0[g] + RTR[g]; e++) chk(router_card(e) == g, "router_card: the card of an expert");
    }
    chk(card_of(0) == 0 && card_of(VOCAB - 1) == NG - 1 && router_card(0) == 0 && router_card(NEXP - 1) == NG - 1, "the ends");
    chk(GW * 3 >= RTR[0] + LATR_C && (GW - 1) * 3 < RTR[0] + LATR_C, "GW: the words of the router gather, no word to spare");
    for (int g = 0; g < NG; g++) {
        std::vector<int> rows(RTR[0] + 1, 0), lat(LATR_C, 0);
        int none = 0;
        for (int w = 0; w < GW; w++) for (int j = 0; j < 3; j++) {
            int r, o;
            if (gather_at(3 * w + j, g, r, o)) { if (r >= 0) { chk(r <= RTR[0], "gather_at: router row in range"); rows[r]++; } else { chk(o >= 0 && o < LATR_C, "gather_at: latent in range"); lat[o]++; } }
            else none++;
        }
        for (int r = 0; r < RTR[g]; r++) chk(rows[r] == 1, "gather_at: every router row once");
        for (int r = RTR[g]; r <= RTR[0]; r++) chk(rows[r] == 0, "gather_at: no router row beyond the card's");
        for (int o = 0; o < LATR_C; o++) chk(lat[o] == 1, "gather_at: every latent column once");
        chk(none == GW * 3 - RTR[g] - LATR_C, "gather_at: the words beyond a card's rows are nothing");
    }
    part("2. card_of, router_card, gather_at, GW");
}

// ---- 3. decay and beta: db_concat, then the loader's packer on the one run
static void decay_beta() {
    std::vector<bf16> w_decay((size_t)24 * H), w_beta((size_t)72 * H);
    for (auto& x : w_decay) x = (bf16)(rng() & 0xffff);
    for (auto& x : w_beta) x = (bf16)(rng() & 0xffff);
    chk(DB_ROWS == 4 * GHC && DB_ROWS % 4 == 0, "db: 4 GHC rows, whole groups of 4 for the packer");
    chk(GHC % 4 == 0 || NG == 4, "the two runs of 2 and 3 cards start at a multiple of 4 rows; 4 cards (6 + 18) go through one run");
    for (int r = 0; r < NG; r++) {
        std::vector<char> db((size_t)DB_ROWS * H * 2);
        db_concat(db.data(), (const char*)w_decay.data(), (const char*)w_beta.data(), r);
        const bf16* rows = (const bf16*)db.data();
        for (int h = 0; h < GHC; h++) chk(!memcmp(rows + (size_t)h * H, w_decay.data() + (size_t)(r * GHC + h) * H, H * 2), "db_concat: decay rows of the card first");
        for (int k = 0; k < 3 * GHC; k++) chk(!memcmp(rows + (size_t)(GHC + k) * H, w_beta.data() + (size_t)(r * 3 * GHC + k) * H, H * 2), "db_concat: then its 3 GHC beta rows");
        // what Delta and k_pf_prep read: db[h] is the decay of head h, db[GHC + 3 h + j] the beta (h, j)
        for (int h = 0; h < GHC; h++) {
            chk(rows[(size_t)h * H] == w_decay[(size_t)(r * GHC + h) * H], "db[h]: decay of head h");
            for (int j = 0; j < 3; j++) chk(rows[(size_t)(GHC + h * 3 + j) * H] == w_beta[(size_t)(r * 3 * GHC + h * 3 + j) * H], "db[GHC + 3 h + j]: beta (h, j)");
        }
        // the loader's packer, as put_at runs it: one run of DB_ROWS rows at row 0 (load.cuh), the bf16 rows in order
        const int nb = H / 32;
        std::vector<char> packed((size_t)DB_ROWS / 4 * row_tile(BF, nb));
        PackP p{}; p.src = (unsigned char*)db.data(), p.dst = packed.data(), p.fmt = BF, p.tc = 0, p.rows = DB_ROWS, p.nb = nb, p.rstr = (u64)H * 2;
        const u64 words = packed.size() / 4;
        all(words, 256, [&] { k_pack(p, words, 1); });
        const bf16* out = (const bf16*)packed.data();
        for (int i = 0; i < DB_ROWS * H; i += 97) chk(out[i] == ((const bf16*)db.data())[i], "k_pack: the rows of the run, in order");
        chk(!memcmp(out, db.data(), db.size()), "k_pack: every value of the run");
        // the place of a second run at row GHC (2 and 3 cards): at / 4 * tile, so it has to start at a multiple of 4 rows
        const int at = GHC, tr = 4;
        if (GHC % 4 == 0) chk((size_t)(at / tr) * row_tile(BF, nb) == (size_t)GHC * H * 2, "the run at GHC starts right after the decay rows");
        else chk((size_t)(at / tr) * row_tile(BF, nb) != (size_t)GHC * H * 2, "6 decay rows would overlap a second run at row 6: hence one run (4 cards)");
    }
    part("3. decay and beta");
}

// ---- 4. exchanges
static void exchanges() {
    for (int r = 0; r < NG; r++) {
        int k = 0;
        for (int g = 0; g < NG; g++) if (g != r) { chk(peer(r, k) == g, "peer: the cards but rank, in order"); k++; }
        for (int i = 0; i < NG - 1; i++) { const int g = (r + 1 + i) % NG; chk(from_of(g, r) == i, "from_of: the place of a sender among the peers of a card: the cards from rank + 1 round, as split_jobs writes and QAll reads"); }
        for (int i = 0; i < NG - 1; i++) chk(peer(r, i) != r && peer(r, i) >= 0 && peer(r, i) < NG && (i == 0 || peer(r, i) > peer(r, i - 1)), "peer: distinct cards, increasing");
    }
    for (int slot = 0; slot < NSL; slot++) for (int s = 0; s < NG; s++) {
        chk(ex_at(slot, s, ARW, 0) == (size_t)slot * NG * ARW * 16 + (size_t)s * ARW * 16, "ex_at: [slot][sender][word]");
        for (int w = 0; w < ARW; w++) chk(ex_at(slot, s, ARW, w) - ex_at(slot, s, ARW, 0) == (size_t)w * 16, "ex_at: 16 bytes a word");
    }
    chk(RB1 == (u64)NSL * NG * ARW * 16 && RB2 - RB1 == (u64)NSL * NG * GW * 16 && RB3 - RB2 == (u64)NSL * NG * LW * 16 && RBT - RB3 == (u64)5 * NG * 16, "the receive buffer: all-reduce, router gather, latent, head");
    for (int slot = 0; slot < NSL; slot++) for (int s = 0; s < NG; s++) {
        const u64 a = RB1 + ex_at(slot, s, GW, GW - 1) + 16, b = RB2 + ex_at(slot, s, LW, LW - 1) + 16;
        chk(a <= RB2 && b <= RB3, "the regions do not run into each other");
    }
    unsigned cnt[2] = {7u, 0u};
    Ex e{}; e.cnt = cnt, e.idx = 3;
    chk(ex_tag(e, 0) == 7u * 256u + 3u + 1u, "ex_tag: the steps the row took part in, times 256, the exchange, 1");
    cnt[0] = 8u, chk(ex_tag(e, 0) == 8u * 256u + 3u + 1u && ex_tag(e, 0) != 7u * 256u + 3u + 1u, "ex_tag: the next step of the row has another tag");
    cnt[0] = 7u;
    for (int idx = 0; idx < 41; idx++) chk(ar_tag(5, idx) != ar_tag(6, idx) && ar_tag(5, idx) <= 255u, "ar_tag: the tag of two steps in a row differ");
    for (int idx : {250, 251, 252, 253, 254}) chk(ar_tag(5, idx) != ar_tag(5, 40), "ar_tag: the head and the passes differ from the blocks");
    // f24 / u24: a 15-bit mantissa, the sign kept; the all-reduce sums the rounded values in card order, the same on every card
    std::vector<float> v[NG];
    for (int g = 0; g < NG; g++) { v[g].resize(ARV); for (float& x : v[g]) x = (float)((int)(rng() % 20001) - 10000) / 64.f; }
    float ref[ARV] = {};
    for (int j = 0; j < ARV; j++) for (int g = 0; g < NG; g++) ref[j] += u24(f24(v[g][j]));
    for (int r = 0; r < NG; r++) {
        float s[ARV] = {};
        for (int g = 0; g < NG; g++) for (int j = 0; j < ARV; j++) s[j] += u24(f24(v[g][j]));
        for (int j = 0; j < ARV; j++) chk(s[j] == ref[j], "the all-reduce's sum in card order is the same on every card");
    }
    for (int i = 0; i < 1000; i++) {
        const float x = ldexpf((float)((int)(rng() % 40001) - 20000), (int)(rng() % 60) - 30), y = u24(f24(x));
        chk((x >= 0) == (y >= 0) && (x == 0.f) == (y == 0.f) && fabsf(y - x) <= fabsf(x) / 16384.f + 1e-38f, "f24 / u24: a 15-bit mantissa, sign and zero kept");
    }
    chk(u24(f24(-0.f)) == -0.f && f24(1.f) == 0x3f8000u, "f24 / u24: -0 and 1");
    // MergeS with 4 cards: {sums, z, m} of the owner and of its three peers (24-bit words), merged as the kernel does (attention_split.cuh), against the exact
    // softmax over all four cards' rows: every card as the owner gives the same rows within the words' rounding
    if constexpr (NG == 4) {
        for (int t = 0; t < 300; t++) {
            float m[4], z[4], o[4][4];
            for (int g = 0; g < 4; g++) {
                m[g] = (float)((int)(rng() % 40) - 20) + (float)(rng() % 1000) / 1000.f, z[g] = (float)(rng() % 1000) / 100.f + 0.01f;
                for (int k = 0; k < 4; k++) o[g][k] = (float)((int)(rng() % 2001) - 1000) / 100.f * z[g];
            }
            float ex[4] = {}, mm = -1e30f;
            for (int g = 0; g < 4; g++) mm = fmaxf(mm, m[g]);
            for (int g = 0; g < 4; g++) for (int k = 0; k < 4; k++) ex[k] += expf(m[g] - mm) * o[g][k];
            for (int k = 0; k < 4; k++) { float zz = 0; for (int g = 0; g < 4; g++) zz += expf(m[g] - mm) * z[g]; ex[k] /= zz; }
            for (int r = 0; r < 4; r++) {
                const int q0 = (r + 1) % 4, q1 = (r + 2) % 4, q2 = (r + 3) % 4;   // in[k]: the word of the sender at place k = from_of(sender, r)
                chk(from_of(q0, r) == 0 && from_of(q1, r) == 1 && from_of(q2, r) == 2, "in[k] is the word of the sender at place k");
                const float M = fmaxf(fmaxf(m[r], m[q0]), fmaxf(m[q1], m[q2]));
                const float cr = expf(fmaxf(m[r] - M, -200.f)), c0 = expf(fmaxf(m[q0] - M, -200.f)), c1 = expf(fmaxf(m[q1] - M, -200.f)), c2 = expf(fmaxf(m[q2] - M, -200.f));
                const float nn = 1.f / (z[r] * cr + u24(f24(z[q0])) * c0 + u24(f24(z[q1])) * c1 + u24(f24(z[q2])) * c2);
                for (int k = 0; k < 4; k++) {
                    const float s = (o[r][k] * cr + u24(f24(o[q0][k])) * c0 + u24(f24(o[q1][k])) * c1 + u24(f24(o[q2][k])) * c2) * nn;
                    chk(fabsf(s - ex[k]) <= 2e-3f * (1.f + fabsf(ex[k])), "MergeS: the four partials against the exact softmax");
                }
            }
        }
    }
    chk(Ar::blocks == ARW / 32 / Ar::WPB && Ar::WPB * 32 <= ARW && ArR::blocks(MAXR, 128) == (MAXR * (ARW / 32) + 3) / 4, "the all-reduce's blocks: warps of 32 records");
    part("4. exchanges");
}

// ---- 5. K/V rows at the bounds
static void kv_bounds() {
    chk(KVBL == 32 && KVRND == 32 * NG && KVPG == 1024 * NG && KVBP == KVPG / KVBL, "blocks of 32 rows, rounds over the cards, pages of 1,024 rows a card (3,072, 2,048 and 4,096 positions on 3, 2 and 4 cards)");
    chk(kv_held(0, KVPG) == kv_pr(true) && kv_pr(true) == KVPG / NG, "a page holds KVPG / NG rows on every card");
    for (int r = 0; r < NG; r++) {
        chk(kv_turn(kv_turn(r)) == r, "kv_turn is an involution");
        const int t = kv_turn(r);
        chk(kv_turn_of(t * KVBL) == t && kv_turn_of(t * KVBL + KVBL - 1) == t, "the block of turn t = kv_turn(r) of a round: card r's positions are those of that turn");
    }
    int held[NG] = {};
    for (int n = 0; n <= 4 * KVPG + 2 * KVRND; n++) {
        if (n) {                                         // position n - 1: its place is the number of earlier positions of its turn
            const int p = n - 1, t = kv_turn_of(p), pl = kv_place(p);
            chk(kv_pos(t, pl) == p, "kv_pos undoes kv_turn_of and kv_place");
            chk(pl / kv_pr(true) == p / KVPG, "a place stays in the page of its position");
            chk(pl == held[t], "places grow with the positions");
            held[t]++;
        }
        for (int t = 0; t < NG; t++) chk(kv_held(t, n) == held[t], "kv_held counts the rows of the first n positions");
    }
    for (int n : {1, 31, 32, 33, 127, 128, 129, 4095, 4096, 4097, 8191, 8192, 16384, 65536}) {
        int sum = 0;
        for (int t = 0; t < NG; t++) sum += kv_held(t, n);
        chk(sum == n, "every position has one row, on one card");
        int most = 0, least = 1 << 30;
        for (int t = 0; t < NG; t++) { most = max(most, kv_held(t, n)), least = min(least, kv_held(t, n)); }
        chk(most - least <= KVBL, "the cards differ by at most one block's rows");
    }
    for (int n = 0; n <= 8192; n += 32) for (int g = 0; g < NG; g++) chk(kv_held(kv_turn(1), n) <= kv_held(kv_turn(g), n), "card 1 (the desktop) never holds more than another");
    const KvMap m = kv_even();
    chk(m.even, "kv_even: the equal split");
    for (int p = 0; p < 3 * KVPG; p++) chk(m.turn_of(p) == kv_turn_of(p) && m.place(p) == kv_place(p) && m.most(p) == kv_held(0, p), "kv_even agrees with the functions");
    chk(m.most(KVPG) == KVPG / NG && m.pr(kv_turn(0)) == KVPG / NG, "a page of positions on the busiest card");
    // the pages of a recurrent state and the pool: SPG state pages of SLY layers beside the K/V pages, no two owners
    const int nl = 10;                                      // 9 layers of K/V and the MTP layer's
    long long pb[NG];
    for (int r = 0; r < NG; r++) pb[r] = (long long)kv_pr(true) * nl * (528 + 132);
    const long long sb = SLY * SBYTES + SLY * RBYTES;
    chk(sb <= pb[0], "a state page fits a K/V page's bytes");
    for (int np : {4, 17, 64}) {                      // two starts and a growth need three pages
        const KvEnds ends = kv_ends(np, 2 * SPG + 1, sb, pb, true);
        KvPool pool(ends);
        chk(pool.total() == np - 1 && pool.tokens() == (np - 1ll) * KVPG, "the pool's pages and tokens");
        PageSet a, b;
        chk(pool.start(a, 1) && pool.start(b, 1) && a.on && b.on && a.kv.size() == 1 && b.kv.size() == 1, "two conversations: a K/V page each");
        bool distinct = true;
        for (int x : a.st) for (int y : b.st) distinct &= x != y;
        chk(distinct && a.st[0] != a.st[SPG - 1], "two states never share a page, nor a state its own");
        chk(pool.grow(a, KVPG + 1) && a.kv.size() == 2 && pool.grow(a, 2 * KVPG) && a.kv.size() == 2, "growth: a second page for the 4,097th row, none for the 8,192nd");
        pool.give(a), pool.give(b);
        chk(!a.on && pool.left() == pool.total(), "given back: every page free again");
    }
    part("5. K/V bounds, pages and state");
}

// ---- 6. the checkpoint through the shared loader
static size_t nbytes(const std::string& dtype, const Shape& s) {
    size_t n = 1; for (long long d : s) n *= (size_t)d;
    return n * (dtype == "BF16" ? 2 : dtype == "F32" ? 4 : dtype == "U8" ? 1 : 0);
}
static std::string quoted(const std::string& s) { return "\"" + s + "\""; }
// one directory with `files` shards; every tensor's data at offset 0 of a sparse file (only the headers are read). drop: a tensor left out; wrong: one with another shape
static std::string write_checkpoint(const std::string& dir, int files, bool mtp, const std::string& drop = "", const std::string& wrong = "") {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::vector<std::string> head(files, "{");
    std::vector<u64> top(files, 0);
    size_t h = 1469598103934665603ull;
    for_each_model_tensor(mtp, [&](const std::string& n, const char* dtype, const Shape& s) {
        if (n == drop) return;
        Shape t = s;
        if (n == wrong) t.back() = t.back() + 1;
        h ^= n.size(); for (char c : n) h = (h ^ (unsigned char)c) * 1099511628211ull;
        const int f = (int)(h % (unsigned)files);
        const size_t nb = nbytes(dtype, t);
        std::string sh = "[";
        for (long long d : t) sh += std::to_string(d) + ",";
        sh.back() = ']';
        if (head[f].size() > 1) head[f] += ",";
        head[f] += quoted(n) + ":{\"dtype\":" + quoted(dtype) + ",\"shape\":" + sh + ",\"data_offsets\":[0," + std::to_string(nb) + "]}";
        top[f] = max<u64>(top[f], nb);
    });
    for (int f = 0; f < files; f++) {
        head[f] += ",\"__metadata__\":{}}";
        std::error_code ec;
        const std::string path = dir + "/model-" + std::to_string(f) + "-of-" + std::to_string(files) + ".safetensors";
        std::ofstream o(path, std::ios::binary);
        const u64 hl = head[f].size();
        char b[8]; for (int i = 0; i < 8; i++) b[i] = (char)(hl >> (8 * i));
        o.write(b, 8); o.write(head[f].data(), (std::streamsize)hl); o.close();
        std::filesystem::resize_file(path, 8 + hl + top[f], ec);   // a hole: the check reads headers only
        chk(!ec, "sparse checkpoint file");
    }
    return dir;
}
static void checkpoint(const std::string& tmp) {
    int emoe = 0, dense = 0, gm = 0, mq = 0;
    for (const Block& b : make_blocks()) gm += !b.mqa, mq += b.mqa, emoe += b.ffn == 'E', dense += b.ffn == '-';
    const size_t mqa = 16, moe = 9 + 512 * 4;              // tensors of an MQA mixer, of an MoE FFN with its 512 experts
    // 4 of the model (embedding, readout, norm, head); a block: its connection and norm (4), an MoE FFN 6 more (connection, norm, reader, pre-norm), a dense one 4;
    // then the mixers' 13 (GDP) or 16 (MQA), the dense FFN's 4 and the MoE's; the last: the MTP layer (4 norms, its mixer and FFN, 2 norms, mtp_linear with its scales)
    const size_t want = 4 + emoe * 10 + dense * 8 + (40 - emoe - dense) * 4 + gm * 13 + mq * mqa + dense * 4 + emoe * moe + 4 + mqa + moe + 4;
    size_t n = 0, experts = 0;
    for_each_model_tensor(true, [&](const std::string& name, const char*, const Shape&) { n++; experts += name.find(".experts.") != std::string::npos; });
    chk(n == want, "every tensor the loader reads: blocks, experts, the MTP layer");
    chk(n == 60585, "the Mistral 5 checkpoint: 60,585 tensors");
    chk(experts == (size_t)(emoe + 1) * 512 * 4, "every expert's four tensors, the MTP layer's included");
    printf("tensors of the checkpoint as the loader reads them: %zu (%d MoE layers, %d dense, %d GDP, %d MQA)\n", n, emoe, dense, gm, mq);
    std::string why;
    chk(!model_preflight(tmp + "/no-such-dir", why, false) && why.find("model directory not found") != std::string::npos, "a missing directory");
    std::filesystem::create_directories(tmp + "/empty");
    chk(!model_preflight(tmp + "/empty", why, false) && why.find("no .safetensors file") != std::string::npos, "a directory without shards");
    chk(model_preflight(write_checkpoint(tmp + "/one", 1, true, "", ""), why, true) && why.empty(), "one shard, the MTP layer: passes");
    chk(model_preflight(write_checkpoint(tmp + "/eight", 8, true, "", ""), why, true), "eight shards: passes");
    chk(!model_preflight(write_checkpoint(tmp + "/nomtp", 3, false, "", ""), why, true) && why.find("mtp_layers.0") != std::string::npos, "without the MTP layer, asked for: names it");
    chk(model_preflight(tmp + "/nomtp", why, false), "... and passes when the MTP layer is not asked for");
    chk(!model_preflight(write_checkpoint(tmp + "/drop", 3, true, "layers.7.attention.w_beta.weight", ""), why, true) && why.find("the checkpoint has no tensor layers.7.attention.w_beta.weight") != std::string::npos, "a missing tensor: the loader's words");
    chk(!model_preflight(write_checkpoint(tmp + "/drop2", 4, true, "layers.23.experts.200.w2.weight_scale", ""), why, true) && why.find("layers.23.experts.200.w2.weight_scale") != std::string::npos, "a missing scale of one expert in the middle");
    chk(!model_preflight(write_checkpoint(tmp + "/drop3", 2, true, "mtp_linear.qscale_weight", ""), why, true) && why.find("mtp_linear.qscale_weight") != std::string::npos, "a missing MTP scale");
    chk(!model_preflight(write_checkpoint(tmp + "/shape", 3, true, "", "layers.2.attention.wk.weight"), why, true) && why.find("tensor layers.2.attention.wk.weight: unexpected type") != std::string::npos, "a wrong shape: the loader's words");
    chk(!model_preflight(write_checkpoint(tmp + "/shape2", 3, true, "", "layers.5.ffn_norm.weight"), why, true) && why.find("tensor layers.5.ffn_norm.weight: unexpected type") != std::string::npos, "a wrong shape of a norm");
    {   // a shard that is not a safetensors file
        const std::string d = write_checkpoint(tmp + "/bad", 2, true, "", "");
        std::ofstream(d + "/zzz.safetensors", std::ios::binary) << "not a tensor file";
        chk(!model_preflight(d, why, true) && why.find("bad header") != std::string::npos, "a broken shard: the loader's words");
    }
    {   // the synthetic checkpoints go: the entries of tmp are listed first (a recursive iterator cannot step over what is removed under it)
        std::vector<std::filesystem::path> left;
        for (const auto& e : std::filesystem::directory_iterator(tmp)) left.push_back(e.path());
        for (const auto& p : left) std::filesystem::remove_all(p);
        std::filesystem::remove(tmp);                     // and the directory itself, empty now
    }
    part("6. the checkpoint");
}

int main(int argc, char** argv) {
    printf("mistral5_cards_unit: %d cards\n", NG);
    tables();
    places();
    decay_beta();
    exchanges();
    kv_bounds();
    const std::string tmp = argc > 1 ? argv[1] : (std::filesystem::temp_directory_path() / "m5_cards_unit").string();
    checkpoint(tmp);
    printf("%s: %ld checks, %ld bad (NG=%d)\n", bad ? "FAILED" : "PASSED", ok + bad, bad, NG);
    return bad ? 1 : 0;
}
