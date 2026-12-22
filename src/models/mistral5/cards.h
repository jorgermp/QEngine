// The split of the model over the cards of the tensor parallel: what each card holds of every weight (ER, NHQ, RTR, VR) and the places that
// follow from it (the row of a token in the head, of an expert in the router; a receive word of the exchanges; the rows of a mixer's decay and beta).
// No CUDA here: the CPU unit tests compile it too (tests/mistral5_cards_unit.cpp). Who holds which K/V row: kv_split.h. The strides of the work
// vectors: kernels.cuh. A piece of engine.h, included inside namespace m5 after the model constants (H, VOCAB, NEXP, LAT, GHC); state.cuh and load.cuh
// read the tables. kv_split.h (NG) comes through kv_pool.h, before the namespace
#pragma once

// the split over the cards. ER: intermediate rows of the experts and the shared experts (4,096); NHQ: MQA query heads (16); RTR: router rows (512)
// beside LATR latent down rows and latent up columns (768); VR: rows of the head (262,144). The 0 arrays: the first row of a card
#if M5_NG == 3
constexpr int ER[NG] = {1376, 1376, 1344}, ER0[NG] = {0, 1376, 2752};
constexpr int NHQ[NG] = {6, 5, 5}, NHQ0[NG] = {0, 6, 11};
constexpr int RTR[NG] = {172, 172, 168}, RTR0[NG] = {0, 172, 344}, LATR = 256;
constexpr int VR[NG] = {87380, 87380, 87384}, VR0[NG] = {0, 87380, 174760};
#elif M5_NG == 4
// four cards: every share is exact (4,096 / 4, 16 / 4, 512 / 4, 768 / 4, 262,144 / 4), none has to be rounded
constexpr int ER[NG] = {1024, 1024, 1024, 1024}, ER0[NG] = {0, 1024, 2048, 3072};
constexpr int NHQ[NG] = {4, 4, 4, 4}, NHQ0[NG] = {0, 4, 8, 12};
constexpr int RTR[NG] = {128, 128, 128, 128}, RTR0[NG] = {0, 128, 256, 384}, LATR = 192;
constexpr int VR[NG] = {65536, 65536, 65536, 65536}, VR0[NG] = {0, 65536, 131072, 196608};
#else
constexpr int ER[NG] = {2048, 2048}, ER0[NG] = {0, 2048};
constexpr int NHQ[NG] = {8, 8}, NHQ0[NG] = {0, 8};
constexpr int RTR[NG] = {256, 256}, RTR0[NG] = {0, 256}, LATR = 384;
constexpr int VR[NG] = {131072, 131072}, VR0[NG] = {0, 131072};
#endif
constexpr int EPC = (ER[0] + 31) / 32;                                     // pieces of 32 expert rows
constexpr int LATR_C = LAT / NG;                                           // latent columns a card owns (router rows, latent up)
constexpr int GW = (RTR[0] + LATR_C + 2) / 3;                             // words of the router gather (kernels/exchange_ar.cuh, router.cuh): three values of a card's router rows and latent columns each

static_assert(GW * 3 >= RTR[0] + LATR_C && (GW - 1) * 3 < RTR[0] + LATR_C, "the router gather reaches the last router row and latent column of a card, with no word to spare");

// Device code cannot read the tables above (a constexpr array of the namespace is not visible there, not even with a constant index): what runs
// on the cards goes through these scalars and the helpers below. Every card but the last has RTRW router rows, the last may have fewer (3 cards: 168)
constexpr int RTRW = RTR[0], RTRL = RTR[NG - 1], VRW = VR[0], VR01 = VR0[1], VR02 = NG > 2 ? VR0[2] : 0, RTR01 = RTR0[1], RTR02 = NG > 2 ? RTR0[2] : 0;
static_assert(RTR0[NG - 1] == (NG - 1) * RTR[0], "the router rows of every card but the last start at card * RTR[0]");
#if M5_NG == 4
static_assert(VR[NG - 1] == VR[0] && RTR[NG - 1] == RTR[0], "4 cards: every card the same rows of the head and the same router rows");
#endif
M5_KVHD int rtr(int g) { return g < NG - 1 ? RTRW : RTRL; }   // router rows of card g
// the card that holds a token's row of the head (step_sample.cuh: the host's pick over all logits of a row)
M5_KVHD int card_of(int id) {
    if constexpr (NG == 4) return id / VRW;
    else if constexpr (NG == 3) return id < VR01 ? 0 : id < VR02 ? 1 : 2;
    else return id < VR01 ? 0 : 1;
}
// the card that holds the router row of expert e (router.cuh, router_prefill.cuh)
M5_KVHD int router_card(int e) {
    if constexpr (NG == 4) return e / RTRW;
    else if constexpr (NG == 3) return e < RTR01 ? 0 : e < RTR02 ? 1 : 2;
    else return e < RTR01 ? 0 : 1;
}
// a word of the router gather carries the values 3 w + j of card g (kernels/router.cuh inlines this mapping; tests/mistral5_cards_unit.cpp
// reads it here): a router row of the card (row), else one of its latent columns (lat, from 0), else nothing (a card with fewer rows
// than the others: 3 cards, card 2). false: nothing
M5_KVFN bool gather_at(int r, int g, int& row, int& lat) {
    const int nr = rtr(g);
    if (r < nr) { row = r, lat = -1; return true; }
    if (r < nr + LATR_C) { row = -1, lat = r - nr; return true; }
    return row = lat = -1, false;
}

// Rows of Layer::db of a GDP mixer, bf16: the card's GHC decay rows, then its 3 GHC beta rows (kernels/attention_gdp.cuh and k_pf_prep read
// db[h] and db[GHC + 3 h + j]). The packer works on groups of 4 rows (load.cuh put_at: the place of a run is at / 4 * tile), so a run has to
// start at a multiple of 4 rows: 8 + 24 (3 cards) and 12 + 36 (2 cards) do; 6 + 18 (4 cards) do not and are concatenated into one run here
constexpr int DB_ROWS = 4 * GHC;
M5_KVFN void db_concat(char* dst, const char* w_decay, const char* w_beta, int r) {   // w_decay [24][H], w_beta [72][H]: the rows of card r, DB_ROWS rows of H bf16
    memcpy(dst, w_decay + (size_t)r * GHC * H * 2, (size_t)GHC * H * 2);
    memcpy(dst + (size_t)GHC * H * 2, w_beta + (size_t)r * 3 * GHC * H * 2, (size_t)3 * GHC * H * 2);
}

// Exchanges (kernels/exchange_ar.cuh): the cards but `rank`, in order, are the receivers of its words; the place of a sender among the peers of
// card `at`; a receive slot holds [slot][sender][word], 16 bytes a word
M5_KVHD int peer(int rank, int i) { return i + (i >= rank); }
M5_KVHD int from_of(int sender, int at) { return (sender - at + NG) % NG - 1; }
M5_KVHD size_t ex_at(int slot, int sender, int words, int w) { return ((size_t)slot * NG + sender) * words * 16 + (size_t)w * 16; }
