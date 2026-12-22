// The checkpoint before CUDA: the block pattern and what the loader (load.cuh, load_basis.cuh) reads of the weights, checked through the shared
// loader (src/common/load_safetensors.h) on the host. model_preflight answers a wrong or missing model as a model error on every way in (qe_create,
// m5_run), never as a CUDA or a device error. No CUDA here: tests/mistral5_cards_unit.cpp compiles it too. A piece of engine.h, included inside namespace m5
// after the model constants (H, VOCAB, NEXP, LAT, GK, GV); <filesystem> and the shared loader come before the namespace, from engine.h
#pragma once

// hybrid_layer_pattern: M GDP mixer, * sparse MQA mixer, - dense FFN, E MoE. A block is a mixer and the FFN after it.
inline constexpr char PATTERN[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
struct Block { int L; bool mqa; char ffn; int F; };   // tensor index of the mixer, 'E' / '-' / 0, tensor index of the FFN
inline std::vector<Block> make_blocks() {             // MoE tensors sit under the index of their mixer, dense ones under their own
    std::vector<Block> b;
    for (int i = 0; PATTERN[i]; i++) {
        const char c = PATTERN[i];
        if (c == 'M' || c == '*') b.push_back({i, c == '*', 0, -1});
        else b.back().ffn = c, b.back().F = c == '-' ? i : b.back().L;
    }
    return b;
}
inline constexpr int GDP_LAYERS = [] { int n = 0; for (int i = 0; PATTERN[i]; i++) n += PATTERN[i] == 'M'; return n; }();   // GDP mixers with a recurrent state
static_assert(SPG * SLY >= GDP_LAYERS, "the pages of a recurrent state hold every GDP layer (pool_init, step_pool.cuh: a page per SLY layers)");
using Shape = std::vector<long long>;

// Every tensor the loader reads, with the type and shape it asks for (Ckpt::get): f(name, dtype, shape) once for each. The rows and columns a
// card takes out of a tensor (r * GHC, RTR0[r], ER0[r]...) are the loader's business; here a tensor is there, or it is not
template <class F> void for_each_model_tensor(bool mtp, F&& f) {
    const Shape h{H}, three{3};
    const auto bf = [&](const std::string& n, const Shape& s) { f(n, "BF16", s); };
    const auto f8 = [&](const std::string& n, long long rows, long long cols) {   // an FP8 linear: bf16 weights, rounded at load, scales of 32 columns
        bf(n + ".weight", {rows, cols}), f(n + ".qscale_weight", "F32", Shape{rows, cols / 32});
    };
    const auto conn = [&](const std::string& c) {   // the reader and the writer of the three streams
        bf(c + ".reader.read_logit", three), bf(c + ".writer.discount.retention_logit", three), bf(c + ".writer.write_logit", three);
    };
    const auto mqa = [&](const std::string& a) {   // a sparse MQA mixer
        f8(a + "wq", 4096, H), f8(a + "wk", 256, H), f8(a + "wv", 256, H), f8(a + "indexer.wq_b", 512, H), f8(a + "wo", H, 4096);
        bf(a + "indexer.wk.weight", {128, H}), bf(a + "indexer.weights_proj.weight", {4, H});
        bf(a + "indexer.q_input_norm.weight", h), bf(a + "indexer.q_input_norm.bias", h), bf(a + "indexer.k_norm.weight", {128}), bf(a + "indexer.k_norm.bias", {128});
    };
    const auto moe = [&](const std::string& x) {   // an MoE FFN, every expert
        bf(x + "gate.weight", {NEXP, H}), bf(x + "routed_expert_down_proj.weight", {LAT, H}), bf(x + "routed_expert_up_proj.weight", {H, LAT});
        f8(x + "shared_experts.w1", 4096, H), f8(x + "shared_experts.w2", H, 4096);
        f(x + "router_biases", "F32", Shape{NEXP}), bf(x + "routed_expert_norm.weight", {LAT});
        for (int i = 0; i < NEXP; i++) {
            const std::string e = x + "experts." + std::to_string(i) + ".";
            f(e + "w1.weight", "U8", {4096, LAT / 2}), f(e + "w1.weight_scale", "U8", {4096, LAT / 32}), f(e + "w2.weight", "U8", {LAT, 2048}), f(e + "w2.weight_scale", "U8", {LAT, 128});
        }
    };
    bf("tok_embeddings.weight", {VOCAB, H}), bf("wide_residual_readout.read_logit", three), bf("norm.weight", h), bf("output.weight", {VOCAB, H});
    for (const Block& b : make_blocks()) {
        const std::string p = "layers." + std::to_string(b.L) + ".", a = p + "attention.", x = "layers." + std::to_string(b.F) + ".";
        conn(p + "attention_connection"), bf(p + "attention_norm.weight", h);
        if (b.mqa) mqa(a);
        else {                                       // a GDP mixer: all the heads, whole tensors (GK keys, GV values and gates a head)
            const int K = 24 * GK, V = 24 * GV;
            bf(a + "wq.weight", {K, H}), bf(a + "wk.weight", {3 * K, H}), bf(a + "wv.weight", {3 * V, H}), bf(a + "wo_gate.weight", {V, H}), bf(a + "wo.weight", {H, V});
            bf(a + "w_decay.weight", {24, H}), bf(a + "w_beta.weight", {72, H});
            bf(a + "q_conv1d.weight", {K, 4}), bf(a + "k_conv1d.weight", {3 * K, 4}), bf(a + "v_conv1d.weight", {3 * V, 4});
            bf(a + "decay.A_log", {24}), bf(a + "decay.dt_bias", {24}), bf(a + "o_norm.weight", {V});
        }
        if (!b.ffn) continue;
        conn(x + "ffn_connection"), bf(x + "ffn_norm.weight", h);
        if (b.ffn == '-') f8(x + "ffn.ffn.w1", 4 * H, H), f8(x + "ffn.ffn.w2", H, 4 * H);
        else bf(x + "shortcut_moe_reader.read_logit", three), bf(x + "shortcut_moe_pre_norm.weight", h), moe(x);
    }
    if (mtp) {
        const std::string p = "mtp_layers.0.";
        bf(p + "attention_norm.weight", h), bf(p + "shortcut_moe_pre_norm.weight", h), bf(p + "ffn_norm.weight", h), bf("mtp_norm.weight", h);
        mqa(p + "attention."), moe(p);
        bf("mtp_norm_e.weight", h), bf("mtp_norm_h.weight", h), f8("mtp_linear", H, 2 * H);
    }
}

// The model directory for the engine: a directory with .safetensors files that the shared loader opens, holding every tensor the loader reads
// with the type and shape it asks for (for_each_model_tensor). false: why says which one, in the loader's words (Ckpt::get)
inline bool model_preflight(const std::string& dir, std::string& why, bool mtp) {
    why.clear();                                        // says which one only when false
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) { why = "model directory not found: " + dir; return false; }
    std::vector<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    if (files.empty()) { why = "no .safetensors file in " + dir; return false; }
    SafeTensors st;
    try { for (const auto& f : files) st.open(f); }
    catch (const std::exception& x) { why = x.what(); return false; }
    bool ok = true;
    for_each_model_tensor(mtp, [&](const std::string& n, const char* dtype, const Shape& shape) {
        if (!ok) return;
        if (!st.has(n)) { why = "the checkpoint has no tensor " + n, ok = false; return; }
        const TensorInfo& t = st.get(n);
        if (t.dtype != dtype || t.shape != shape) { why = "tensor " + n + ": unexpected type " + t.dtype + " or shape", ok = false; }
    });
    return ok;
}
