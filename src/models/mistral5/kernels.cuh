// Mistral 5 device code: constants and the role pieces in their fixed order. Included once, by engine.cu, inside
// namespace m5. One launch = one k_stage kernel whose blocks run different jobs (kernels/step_jobs.cuh).
// Row dimension: every job gets `row` (the row of the step); per-row vectors sit at a fixed stride. A one-row launch
// compiles with row = 0, so the strides cost nothing. A row's result does not depend on the number of rows.
typedef unsigned long long u64;
typedef unsigned short bf16;
#define DI __device__ __forceinline__
#define HD __host__ __device__

enum { I8 = 0, F8 = 1, F4 = 2, BF = 3 };                 // INT8 g128 (bf16 scale), E4M3 + E8M0/32, E2M1 + E8M0/32, bf16
enum { E_RAW = 0, E_CONV = 1, E_ACT = 2 };               // GEMV epilogues: fp32; conv + SiLU; squared ReLU
enum { IN_RAW = 0, IN_RMS = 1, IN_LN = 2, IN_HEAD = 3 }; // GEMV inputs: as stored; RMS norm; LayerNorm; RMS norm per head
// per-row strides of the work vectors (elements). GDP norm partials 16 x GHC: 3 cards 128, 2 cards 256, 4 cards 96 -> 128 (Hc takes 64 at a time)
// (2 cards: GDP rows 9,216, router + latent rows 640, MQA 8 heads, shared / dense rows 6,144, expert rows 2,048;
//  4 cards: GDP rows 4,608, router + latent rows 384, MQA 4 heads, shared / dense rows 3,072, expert rows 1,024)
constexpr int RS = 3088, SSS = NG == 2 ? 256 : 128, YS = NG == 3 ? 6144 : NG == 4 ? 4608 : 9216, DBS = 160, RDS = NG == 3 ? 512 : NG == 4 ? 384 : 640,
              XOS = NG == 2 ? 2048 : 1536, ASS = NG == 3 ? 4096 : NG == 4 ? 3072 : 6144, A1S = TOPK * (NG == 3 ? 1408 : NG == 4 ? 1024 : 2048), W2S = TOPK * LAT, ISS = 16, PTS = 64 * 392;
// groups of heads of the split attention's partials (Attn<SP>, AttnW, MergeS): 3 cards: a group per card (6, 5, 5 heads); 2 and 4 cards: 4 groups of 4,
// two and one per card (Attn holds at most 6 heads)
constexpr int NGRP = NG == 3 ? 3 : 4;
constexpr int GQR = GHC * GK, GOR = GHC * GV;            // GDP rows per card: of q, of the gate (= wo input); k rows 3 GQR, v rows 3 GOR
// latent up (LATR_C inputs): BfG<8, 1, 2> over 256 on 3 cards, BfG<4, 3, 1> over 384 on 2, BfG<2, 3, 1> over 192 on 4 (UpW, the walk for many rows, knows only the first)
constexpr int UPG[3] = {NG == 3 ? 8 : NG == 4 ? 2 : 4, NG == 3 ? 1 : 3, NG == 3 ? 2 : 1};
#define M5_UPG UPG[0], UPG[1], UPG[2]
static_assert(UPG[0] * UPG[1] * 32 == LATR_C && (UPG[0] & (UPG[0] - 1)) == 0, "the walk of the latent up covers a card's latent columns, whole 32-column blocks");
// GEMVs whose input grows on 2 and 4 cards cover CH x NW chunks of 8 blocks: GDP wo (16 -> 24 / 12 blocks: NW), MQA wo (48 -> 64 / 32: CH), MTP linear (64 -> 96 / 48: CH)
constexpr int WOG_NW = NG == 2 ? 3 : 2, WOM_CH = NG == 2 ? 4 : NG == 3 ? 3 : 2, MTL_CH = NG == 2 ? 3 : 2;
constexpr int DFR = 12288 / NG, MTC = 2 * H / NG;        // dense FFN rows per card; MTP input columns per card
constexpr int NPS = 8;                                   // partial sums of the shared or dense w2 (psh)
constexpr int RREC = 16 * ARW;                           // floats of one row's residual record
static_assert(WOG_NW * 8 >= GOR / 32 && WOM_CH * 2 * 8 >= NHQ[0] * 8 && MTL_CH * 4 * 8 >= MTC / 32, "the GEMVs of GDP wo, MQA wo and the MTP linear reach every block of their input");
static_assert(YS >= 4 * GQR + 4 * GOR && YS >= NHQ[0] * 256 + 1024, "the GDP rows of a card (q, k x 3, v x 3, gate) and the MQA rows (its query heads, 512 index query, 512 keys + values) fit YS");
static_assert(RDS >= RTR[0] + LATR_C && XOS >= 16 * GV && XOS >= GOR, "router + latent down rows fit RDS; the MQA output (16 heads) and the GDP output of a card fit XOS");
static_assert(ASS >= ER[0] && ASS >= DFR && A1S >= TOPK * ER[0], "the expert rows (shared experts) and the dense rows fit ASS, the first expert rows of a token A1S");
static_assert(SSS >= 16 * GHC && SSS % 64 == 0 && NGRP * (NG == 3 ? 6 : 4) >= 16, "GDP norm partials fit SSS, the head groups cover the 16 heads");

#include "../../common/kernels/img_rows.cuh"           // g_img, emb_row: rows of the image table in place of token rows (ids >= kImgToken)
#include "kernels/kv_place.cuh"
#include "kernels/format.cuh"
#include "kernels/step_jobs.cuh"
#include "kernels/step_gemv.cuh"
#include "kernels/step_gemv_tc.cuh"
#include "kernels/step_gemv_col.cuh"
#include "kernels/step_gemv_rows.cuh"
#include "kernels/hc.cuh"
#include "kernels/exchange_ar.cuh"
#include "kernels/router.cuh"
#include "kernels/moe.cuh"
#include "kernels/attention_gdp.cuh"
#include "kernels/kv.cuh"
#include "kernels/attention_indexer.cuh"
#include "kernels/attention.cuh"
#include "kernels/attention_split.cuh"
#include "kernels/head.cuh"
#include "kernels/head_sample.cuh"
#include "kernels/step_rows.cuh"
#include "kernels/load_pack.cuh"
#include "kernels/prefill_gemm.cuh"
#include "kernels/prefill_gemm8.cuh"
#include "kernels/exchange_prefill.cuh"
#include "kernels/router_prefill.cuh"
#include "kernels/attention_gdp_prefill.cuh"
#include "kernels/attention_prefill.cuh"
#include "kernels/drafter.cuh"
