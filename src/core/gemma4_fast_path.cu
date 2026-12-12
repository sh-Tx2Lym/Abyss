// src/core/gemma4_fast_path.cu - Google Gemma 4 26B-A4B (GGUF arch gemma4) on the qwen35moe fast path (Glm5Model
// members): the weights (gem4_bind, from qwen35_bind), the caches and scratch (gem4_alloc, from qwen35_alloc) and the
// one-token decode (fast_gem4_layers, from fast_qwen35_layers).  The math is the model's own (transformers'
// modeling_gemma4.py; the float64 reference bench/gemma4/ref_gemma4.py checks it on the GGUF's weights):
//   embedding   R = token_embd[t] * gem_emb_scale (sqrt(n_embd))
//   a layer     x = rms(R) * attn_norm; m = attention(x); R += rms(m) * post_attention_norm
//               dense: f1 = rms(down(gelu_tanh(gate x1) * up x1)) * post_ffw_norm_1, x1 = rms(R) * ffn_norm
//               MoE:   f2 = rms(sum_e w_e expert_e(x2)) * post_ffw_norm_2, x2 = rms(R) * pre_ffw_norm_2, the router a
//                      softmax over W . (rms(R) * ffn_gate_inp.scale / sqrt(n_embd)), the top-k renormalised, times
//                      ffn_down_exps.scale[e] (the shared MoE path: gating 2, nv_scale's down half)
//               R = (R + rms(f1 + f2) * post_ffw_norm) * layer_output_scale
//   attention   q = rope(rms(q_proj x) * q_norm), k = rope(rms(k_proj x) * k_norm), v = rms(v_proj x) (no weight; a full
//               layer without attn_v: v = rms(k_proj x)), NEOX pairs (j, j + hd / 2), GQA, scale 1.  A window layer
//               (gem_swa) sees its last n_swa positions (itself too) from a ring of n_swa rows (position j in row
//               j % n_swa), head_dim gem_hd_swa, RoPE base rope_base_swa over every pair; a full layer every position,
//               head_dim head_dim, rope_base with the GGUF's rope_freqs factors (a pair's frequency / factor: the
//               proportional RoPE turns only the first pairs)
//   head        rms(R) * output_norm -> head_x / head_xq (fast_token's output rows on the tied output.weight, then the
//               final logit softcap ink_softcap)
// The prompt path (A40; prefill_half's gem4 branches call gem4_prompt_*): the same layer over a chunk's rows - the
// projections FP16 GEMMs, the head prep the part hprep::head_prep_rows, a window layer's attention the part
// w12::gqa_prompt_d (gk::prompt_attn: the window before p0 from the ring, the chunk's own rows from their new rows, then
// into the ring), a full layer's (head dim 512) the token path's attend a row; the dense FFN here (FP16 GEMMs, the GELU
// GLU), the MoE the shared prompt code with the router reading rx (in ffn's rows until the routed sum starts there);
// each layer's residual finished at its end (gem4_prompt_ffn_out), so the next layer's norm reads R as it is.
// The caches: FP16 rows [row][n_kv][hd] a layer (K and V); the window layers' rings ride the qwen35 snapshot
// (q35_snap_copy).  One GPU holds every layer (no split yet); prompts run token by token (no batched prompt path yet).
// Dumps (GLM_CB_DIR): <name>-<il>.bin a position's floats appended a call - inp_embd-0, attn_norm / attn_out /
// attn_post / ffn_dense / ffn_moe / l_out per layer, result_norm-0 (GLM_CB_FROM=<position>: from there on).
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/gemma4_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/head_prep_rows.hpp"
#include "strata/kernels/gqa_decode.hpp"
#include "strata/kernels/kv8_rows.cuh"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qtypes.hpp"

#include <cublas_v2.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace gk = strata::kernels::gem4;
namespace hp = strata::kernels::hprep;
namespace gb = strata::kernels::glmb;

// gemma4's per-layer weights beyond FastState::Layer's, its scratch and RoPE tables (FastState::gem4)
struct Gem4 {
    struct L {
        const float *post1 = nullptr, *pre2 = nullptr, *post2 = nullptr, *postf = nullptr, *rsc = nullptr, *lsc = nullptr;
        bool v_is_k = false;
        int hd = 0, kv = 0;
    };
    std::vector<L> l;
    std::vector<void*> owned;
    float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr, *qr = nullptr, *ao = nullptr, *d1 = nullptr, *d2 = nullptr,
          *rx = nullptr, *att = nullptr;
    void* aoq = nullptr;
    double *freq = nullptr, *freq_swa = nullptr;
    float2 *cs = nullptr, *cs_swa = nullptr;
    int first = -1, first_swa = -1;   // the token's first layer of each kind (writes its RoPE table)
    size_t att_floats = 0;
    float* dpart = nullptr;   // (the decode attention's split rows: the part gqad::attend, A40)
    int dmax = 0;
    int kv = 0;   // --kv int8 (STRATA_GLM_KV_Q35=2, A40): the full layers' caches int8 (kv8_rows.cuh), the rings FP16
    // images (A40): a prompt sub-batch's rows' last visible key on the window layers (prompt_attn's qhi), the device
    // copy (owned) and the host's last upload (the window layers of a sub-batch share it)
    int* qhi_d = nullptr;
    int qhi_cap = 0;
    std::vector<int> qhi_h;
    // the verify window (A40, gem4_win_attn): its columns' q / k / v, roped q, heads' output (and q8_1), the RoPE rows
    // of each kind (written at the window's first layer of the kind) - allocated at the first window (owned)
    float *wq = nullptr, *wk = nullptr, *wv = nullptr, *wqr = nullptr, *wao = nullptr;
    void* waoq = nullptr;
    float2 *wcs = nullptr, *wcs_swa = nullptr;
    struct Gem4Mtp* mtp = nullptr;   // the drafter (A40 ⑥, gem4_mtp_load; its memory in owned)
};

// the drafter (gemma4-assistant): its tensors as the GEMVs take them, its RoPE tables and scratch (all device)
struct Gem4Mtp {
    struct W { const void* p = nullptr; int type = 0; int n_in = 0, n_out = 0; };
    struct L {
        const float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr,
                    *lsc = nullptr;
        W q, o, gate, up, down;
        bool swa = false;
        int hd = 0, kv = 0, trunk = -1;   // (the trunk's layer whose cache it reads)
    };
    std::vector<L> l;
    W pre, post, head;
    const float* out_norm = nullptr;
    int E = 0, EB = 0, FF = 0, H = 0, V = 0;
    double *freq = nullptr, *freq_swa = nullptr;
    float2 *cs = nullptr, *cs_swa = nullptr;
    int64_t cs_pos = -1;   // (the position the RoPE rows are of: a chain's steps share it)
    float *cat = nullptr, *hres = nullptr, *x = nullptr, *q = nullptr, *qr = nullptr, *ao = nullptr, *mix = nullptr,
          *gt = nullptr, *up = nullptr, *logits = nullptr;
    void *catq = nullptr, *xq = nullptr, *aoq = nullptr, *gq = nullptr;
    int* tok = nullptr;
    size_t bytes = 0;
};

namespace {
int64_t gem_dump_pos = 0;
void gem_dump(cudaStream_t s, const char* name, int il, const float* dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    static const int64_t from = getenv("GLM_CB_FROM") != nullptr ? std::atoll(getenv("GLM_CB_FROM")) : 0;
    if (dir == nullptr || !dir[0] || gem_dump_pos < from) return;
    cudaStreamSynchronize(s);
    std::vector<float> h((size_t) n);
    cudaMemcpy(h.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost);
    const std::string p = std::string(dir) + "/" + name + "-" + std::to_string(il) + ".bin";
    if (FILE* f = std::fopen(p.c_str(), "ab")) {
        std::fwrite(h.data(), 4, h.size(), f);
        std::fclose(f);
    }
}
size_t al(size_t b) { return (b + 255u) & ~(size_t) 255u; }
int gem_cus_decode() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        return cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess ? v : 0;
    }();
    return n;
}
}  // namespace

void Glm5Model::gem4_bind(int il, std::string& missing) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (F->gem4 == nullptr) {
        F->gem4 = new Gem4();
        F->gem4->l.assign((size_t) g.n_layers, Gem4::L{});
    }
    Gem4::L& G = F->gem4->l[(size_t) il];
    auto& Ly = F->L[(size_t) il];
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto f32 = [&](const char* n) -> const float* {
        auto it = w_.find(P + n);
        if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
        return it->second;
    };
    const auto q = [&](const char* n, int64_t n_in, int64_t n_out) -> WSlot {
        const auto it = ws_map_.find(P + n);
        if (it == ws_map_.end() || it->second.type == 0) {
            if (const auto b = w16_.find(P + n); b != w16_.end()) return WSlot{nullptr, gf::kTypeBF16, b->second, n_in, n_out};
            if (const auto f = w_.find(P + n); f != w_.end()) return WSlot{f->second, gf::kTypeF32, f->second, n_in, n_out};
            missing += P + n + " (quant) ";
            return WSlot{};
        }
        if (!gf::mv_supported(it->second.type)) {
            missing += P + n + " (type " + std::to_string(it->second.type) + ") ";
            return WSlot{};
        }
        if ((it->second.n_in != 0 && it->second.n_in != n_in) || (it->second.n_out != 0 && it->second.n_out != n_out))
            missing += P + n + " (shape " + std::to_string(it->second.n_in) + "x" + std::to_string(it->second.n_out) +
                       ", expected " + std::to_string(n_in) + "x" + std::to_string(n_out) + ") ";
        return it->second;
    };
    const bool swa = g.gem_is_swa(il);
    const int E = g.n_embd, H = g.n_head;
    G.hd = swa ? g.gem_hd_swa : g.head_dim;
    G.kv = swa ? g.gem_kv_swa : g.attn_head_kv;
    Ly.lag_swa = swa;
    Ly.attn_norm = f32("attn_norm.weight");
    Ly.post_norm = f32("post_attention_norm.weight");
    Ly.ffn_norm = f32("ffn_norm.weight");
    Ly.q_norm = f32("attn_q_norm.weight");
    Ly.k_norm = f32("attn_k_norm.weight");
    Ly.aq = q("attn_q.weight", E, (int64_t) H * G.hd);
    Ly.ak = q("attn_k.weight", E, (int64_t) G.kv * G.hd);
    G.v_is_k = ws_map_.find(P + "attn_v.weight") == ws_map_.end() && w_.find(P + "attn_v.weight") == w_.end() &&
               w16_.find(P + "attn_v.weight") == w16_.end();
    if (G.v_is_k && swa) missing += P + "attn_v.weight (a window layer's) ";
    if (!G.v_is_k) Ly.av = q("attn_v.weight", E, (int64_t) G.kv * G.hd);
    Ly.out = q("attn_output.weight", (int64_t) H * G.hd, E);
    Ly.ffn_gate = q("ffn_gate.weight", E, g.n_ff_dense);
    Ly.ffn_up = q("ffn_up.weight", E, g.n_ff_dense);
    Ly.ffn_down = q("ffn_down.weight", g.n_ff_dense, E);
    G.post1 = f32("post_ffw_norm_1.weight");
    G.pre2 = f32("pre_ffw_norm_2.weight");
    G.post2 = f32("post_ffw_norm_2.weight");
    G.postf = f32("post_ffw_norm.weight");
    G.rsc = f32("ffn_gate_inp.scale");
    G.lsc = f32("layer_output_scale.weight");
}

bool Glm5Model::gem4_alloc(std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (l0_ != 0 || l1_ != g.n_layers) {
        err = "gemma4: a layer split is not supported yet (one GPU holds every layer)";
        return false;
    }
    if (F->gem4 == nullptr) {
        err = "gemma4: the layers are not bound";
        return false;
    }
    Gem4& G = *F->gem4;
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    // a window layer's ring: its n_swa rows - with the verify window (STRATA_GEM4_WINDOW=1) kVerifyMax - 1 more, so a
    // window's new rows do not overwrite the keys its first column still sees (the attention cuts the window by
    // position, gqad::attend; the old attend - STRATA_GEM4_ATTEND_OLD - needs ring = window and is off then)
    const int64_t swa_rows = std::min<int64_t>(ctx, (int64_t) g.n_swa + (gem4_window_env() ? kVerifyMax - 1 : 0));
    const int H = g.n_head, HDm = std::max(g.head_dim, g.gem_hd_swa);
    const int KVm = std::max(g.attn_head_kv * g.head_dim, g.gem_kv_swa * g.gem_hd_swa);
    G.att_floats = std::max(gk::attend_floats(H, g.head_dim, ctx), gk::attend_floats(H, g.gem_hd_swa, swa_rows));
    // --kv int8 (STRATA_GLM_KV_Q35=2): the full layers' rows int8 (hd + hd / 16 bytes against FP16's 2 hd); the window
    // layers' rings (25 x 1024 rows) stay FP16.  The other --kv formats are not served here
    {
        const char* kv = getenv("STRATA_GLM_KV_Q35");
        const int want = kv != nullptr ? std::max(0, std::min(3, std::atoi(kv))) : 0;
        G.kv = want == 2 ? 2 : 0;
        if (want != 0 && want != 2)
            std::fprintf(stderr, "gemma4: --kv %s is not supported (int8 is) - the KV caches stay FP16\n", want == 1 ? "q4_0" : "k8v4");
    }
    const auto row_b = [&](int il) {
        const auto& L = G.l[(size_t) il];
        return (size_t) L.kv * (G.kv == 2 && !g.gem_is_swa(il) ? (size_t) strata::kernels::kv8::row_bytes(L.hd) : (size_t) L.hd * 2);
    };
    size_t cache = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        const size_t rows = (size_t) (g.gem_is_swa(il) ? swa_rows : ctx);
        cache += 2 * al(rows * row_b(il));
    }
    const size_t E = (size_t) g.n_embd;
    // the part gqad::attend's split rows: a split takes up to 256 keys, and short contexts split up to 2 x the
    // device's compute units / the KV heads (128 covers 64 of them at one KV head)
    G.dmax = (int) ((ctx + 255) / 256) + 128;
    const size_t dpart = strata::kernels::gqad::part_floats(H, HDm, G.dmax);
    size_t bytes = al(dpart * 4) + cache + al((size_t) H * HDm * 4) * 3 + al((size_t) KVm * 4) * 2 + al((size_t) H * HDm / 32 * 36) +
                   al(E * 4) * 3 + al(G.att_floats * 4) + al((size_t) g.head_dim / 2 * 8) + al((size_t) g.gem_hd_swa / 2 * 8) +
                   al((size_t) g.head_dim / 2 * 8) + al((size_t) g.gem_hd_swa / 2 * 8) + 256;
    void* base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "gemma4: the KV caches and scratch (" + std::to_string(bytes >> 20) + " MB for " + std::to_string(ctx) +
              " tokens) did not allocate";
        return false;
    }
    G.owned.push_back(base);
    cudaMemset(base, 0, bytes);
    qwen35_state_ = base;   // (qwen35_reset / the snapshot see a fast-path state)
    uint8_t* at = (uint8_t*) base;
    const auto take = [&](size_t b) {
        uint8_t* p = at;
        at += al(b);
        return p;
    };
    for (int il = 0; il < g.n_layers; ++il) {
        auto& Ly = F->L[(size_t) il];
        const auto& L = G.l[(size_t) il];
        Ly.lag_ring = (int) (g.gem_is_swa(il) ? swa_rows : ctx);
        (void) L;
        Ly.kc = (uint16_t*) take((size_t) Ly.lag_ring * row_b(il));   // (int8 rows: bytes behind the uint16_t pointer)
        Ly.vc = (uint16_t*) take((size_t) Ly.lag_ring * row_b(il));
    }
    G.qraw = (float*) take((size_t) H * HDm * 4);
    G.qr = (float*) take((size_t) H * HDm * 4);
    G.ao = (float*) take((size_t) H * HDm * 4);
    G.kraw = (float*) take((size_t) KVm * 4);
    G.vraw = (float*) take((size_t) KVm * 4);
    G.aoq = take((size_t) H * HDm / 32 * 36);
    G.d1 = (float*) take(E * 4);
    G.d2 = (float*) take(E * 4);
    G.rx = (float*) take(E * 4);
    G.att = (float*) take(G.att_floats * 4);
    G.freq = (double*) take((size_t) g.head_dim / 2 * 8);
    G.freq_swa = (double*) take((size_t) g.gem_hd_swa / 2 * 8);
    G.cs = (float2*) take((size_t) g.head_dim / 2 * 8);
    G.cs_swa = (float2*) take((size_t) g.gem_hd_swa / 2 * 8);
    G.dpart = (float*) take(dpart * 4);   // (last: the arena's head is the caches' - qwen35_state_ - as before A40)
    for (int il = g.n_layers - 1; il >= 0; --il) (g.gem_is_swa(il) ? G.first_swa : G.first) = il;
    // the pairs' frequencies: a window layer base_swa^(-2j / hd_swa); a full layer base^(-2j / hd) / rope_freqs[j]
    {
        const int np = g.head_dim / 2, nps = g.gem_hd_swa / 2;
        std::vector<float> ff((size_t) np, 1.0f);
        if (const auto it = w_.find("rope_freqs.weight"); it != w_.end())
            cudaMemcpy(ff.data(), it->second, (size_t) np * 4, cudaMemcpyDeviceToHost);
        std::vector<double> fr((size_t) np), fs((size_t) nps);
        int turning = 0;
        for (int j = 0; j < np; ++j) {
            fr[(size_t) j] = std::pow((double) g.rope_base, -2.0 * j / (double) g.head_dim) / (double) ff[(size_t) j];
            turning += fr[(size_t) j] * (double) ctx > 1e-6;
        }
        for (int j = 0; j < nps; ++j) fs[(size_t) j] = std::pow((double) g.rope_base_swa, -2.0 * j / (double) g.gem_hd_swa);
        if (cudaMemcpy(G.freq, fr.data(), (size_t) np * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(G.freq_swa, fs.data(), (size_t) nps * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "gemma4: the RoPE frequencies did not upload";
            return false;
        }
        int n_swa_l = 0;
        for (int il = 0; il < g.n_layers; ++il) n_swa_l += g.gem_is_swa(il);
        std::fprintf(stderr, "gemma4: CUDA%d %d window layers (%d KV heads x %d, rings of %lld rows), %d full layers (%d KV "
                             "heads x %d, %d of %d RoPE pairs turning) - KV caches %.2f GB for %lld tokens%s\n",
                     dev_, n_swa_l, g.gem_kv_swa, g.gem_hd_swa, (long long) swa_rows,
                     g.n_layers - n_swa_l, g.attn_head_kv, g.head_dim, turning, np, (double) cache / 1073741824.0,
                     (long long) ctx, G.kv == 2 ? " (--kv int8: the full layers' caches int8, the rings FP16)" : "");
    }
    q35_kv_b_ = cache;
    q35_kv8_b_ = 0;
    return true;
}

void Glm5Model::gem4_free() {
    if (fast_ == nullptr || fast_->gem4 == nullptr) return;
    for (void* p : fast_->gem4->owned) cudaFree(p);
    if (fast_->gem4->qhi_d != nullptr) cudaFree(fast_->gem4->qhi_d);
    if (qwen35_state_ != nullptr && !fast_->gem4->owned.empty() && qwen35_state_ == fast_->gem4->owned[0]) qwen35_state_ = nullptr;
    delete fast_->gem4;
    fast_->gem4 = nullptr;
}

// the window layers' rings, the runs the qwen35 snapshot keeps (a full layer's rows past the snapshot are written again)
size_t Glm5Model::gem4_ring_bytes(int il) const {
    const FastState* F = fast_;
    if (F == nullptr || F->gem4 == nullptr || !g_.gem_is_swa(il)) return 0;
    const auto& L = F->gem4->l[(size_t) il];
    return (size_t) F->L[(size_t) il].lag_ring * L.kv * L.hd * 2;
}

// ---------------------------------------------------------------- the verify window (A40)
// STRATA_GEM4_WINDOW=1 (default off): Gemma 4's verify window - the engine's n-gram drafts (STRATA_DS4_SPEC) checked
// T at a time (dsv4_verify.cu's verify_part_gem4); the window layers' rings get kVerifyMax - 1 spare rows (gem4_alloc)
bool Glm5Model::gem4_window_env() {
    static const bool on = [] { const char* v = getenv("STRATA_GEM4_WINDOW"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

void Glm5Model::gem4_win_w(int il, const float* w[6]) const {
    const auto& L = fast_->gem4->l[(size_t) il];
    w[0] = L.post1;
    w[1] = L.pre2;
    w[2] = L.post2;
    w[3] = L.postf;
    w[4] = L.rsc;
    w[5] = L.lsc;
}

namespace {
// the window's GEMVs: gf::mvn over the columns (the weights read once) where it has the type, else mv a column;
// STRATA_GEM4_VERIFY_EXACT=1: mv()'s sums a column (on HIP mvn_mv is a mv a column - the weights read T times)
bool gem_mvn(const gf::MvJob* j, int n, int T, cudaStream_t s) {
    static const bool exact = [] { const char* v = getenv("STRATA_GEM4_VERIFY_EXACT"); return v != nullptr && std::atoi(v) != 0; }();
    if (T == 1) return gf::mv(j, n, s);
    bool all = !exact;
    for (int i = 0; i < n && all; ++i) all = gf::mvn_supported(j[i].type);
    if (all) return gf::mvn(j, n, T, s);
    return gf::mvn_mv(j, n, T, s);
}
}  // namespace

bool Glm5Model::gem4_win_attn(int il, int64_t p0, int T, const float* x, const void* xq, float* mixer, cudaStream_t s,
                              std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    Gem4& G = *F->gem4;
    const int E = g.n_embd, H = g.n_head, TM = kVerifyMax;
    const int HDm = std::max(g.head_dim, g.gem_hd_swa);
    const int KVm = std::max(g.attn_head_kv * g.head_dim, g.gem_kv_swa * g.gem_hd_swa);
    if (G.wq == nullptr) {   // (the first window: its scratch)
        const size_t qf = (size_t) TM * H * HDm, kf = (size_t) TM * KVm;
        const size_t bytes = al(qf * 4) * 3 + al(kf * 4) * 2 + al(qf / 32 * 36) + al((size_t) TM * HDm / 2 * 8) * 2;
        void* base = nullptr;
        if (cudaMalloc(&base, bytes) != cudaSuccess) {
            cudaGetLastError();
            err = "gemma4 verify: the window's scratch did not allocate";
            return false;
        }
        G.owned.push_back(base);
        uint8_t* at = (uint8_t*) base;
        const auto take = [&](size_t b) { uint8_t* p = at; at += al(b); return p; };
        G.wq = (float*) take(qf * 4);
        G.wqr = (float*) take(qf * 4);
        G.wao = (float*) take(qf * 4);
        G.wk = (float*) take(kf * 4);
        G.wv = (float*) take(kf * 4);
        G.waoq = take(qf / 32 * 36);
        G.wcs = (float2*) take((size_t) TM * HDm / 2 * 8);
        G.wcs_swa = (float2*) take((size_t) TM * HDm / 2 * 8);
    }
    const auto& Ly = F->L[(size_t) il];
    const auto& L = G.l[(size_t) il];
    const bool swa = Ly.lag_swa;
    const int HD = L.hd, KV = L.kv;
    // the projections over the columns (row t of q at wq + t H HD, of k / v at wk / wv + t KV HD)
    gf::MvJob j[3];
    int nj = 0;
    j[nj++] = {Ly.aq.q, xq, x, G.wq, nullptr, 1.0f, Ly.aq.type, E, H * HD};
    j[nj++] = {Ly.ak.q, xq, x, G.wk, nullptr, 1.0f, Ly.ak.type, E, KV * HD};
    if (!L.v_is_k) j[nj++] = {Ly.av.q, xq, x, G.wv, nullptr, 1.0f, Ly.av.type, E, KV * HD};
    if (!gem_mvn(j, nj, T, s)) { err = "gemma4 verify: the attention projections"; return false; }
    float2* cs = swa ? G.wcs_swa : G.wcs;
    if (il == (swa ? G.first_swa : G.first)) hp::rope_rows(swa ? G.freq_swa : G.freq, HD / 2, p0, T, cs, s);
    // the head prep of the T rows: their K / V rows into the cache (ring rows (p0 + t) % lag_ring) before any column
    // attends - column t sees positions <= p0 + t (gqad::attend cuts by position: a later column's row is not visible)
    const hp::Rows hr{G.wq, (int64_t) H * HD, G.wk, (int64_t) KV * HD, L.v_is_k ? G.wk : G.wv, (int64_t) KV * HD,
                      Ly.q_norm, Ly.k_norm, nullptr, g.norm_eps, H, KV, HD, cs, p0, T, Ly.lag_ring, Ly.kc, Ly.vc,
                      G.wqr, (int64_t) H * HD, swa ? 0 : G.kv};
    if (!hp::head_prep_rows(hr, s)) { err = "gemma4 verify: the head prep"; return false; }
    for (int t = 0; t < T; ++t) {
        const strata::kernels::gqad::Args da{G.wqr + (size_t) t * H * HD, Ly.kc, Ly.vc, (int64_t) Ly.lag_ring, H, KV, HD,
                                             p0 + t, swa ? (int) g.n_swa : 0, 1.0f, G.dpart, G.dmax,
                                             G.wao + (size_t) t * H * HD, swa ? 0 : G.kv};
        if (!strata::kernels::gqad::attend(da, gem_cus_decode(), s)) { err = "gemma4 verify: the attention"; return false; }
    }
    gf::quantize_q8_1(G.wao, G.waoq, T * H * HD, s);
    gf::MvJob o = {Ly.out.q, G.waoq, G.wao, mixer, nullptr, 1.0f, Ly.out.type, H * HD, E};
    if (!gem_mvn(&o, 1, T, s)) { err = "gemma4 verify: the attention output"; return false; }
    return true;
}

bool Glm5Model::fast_gem4_layers(int64_t p, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    bool pf_pending = false;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    if (F->gem4 == nullptr || F->gem4->att == nullptr) { err = "gemma4: the scratch is not allocated"; return false; }
    Gem4& G = *F->gem4;
    const int E = g.n_embd, H = g.n_head;
    if (p >= std::max<int64_t>(max_ctx_, 1)) { err = "gemma4: position " + std::to_string(p) + " is past the context"; return false; }
    gem_dump_pos = p;
    if (F->prof_on) F->mark("start");
    gk::scale(state_, g.gem_emb_scale, E, s);
    if (dumps) gem_dump(s, "inp_embd", 0, state_, E);
    const float inv_sqrt_e = 1.0f / std::sqrt((float) E);
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const auto& L = G.l[(size_t) il];
        const bool swa = Ly.lag_swa;
        const int HD = L.hd, KV = L.kv;
        // ---- attention
        gf::rms_q8(state_, nullptr, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
        if (dumps) gem_dump(s, "attn_norm", il, F->x, E);
        gf::MvJob j[3];
        int nj = 0;
        j[nj++] = {Ly.aq.q, F->xq, F->x, G.qraw, nullptr, 1.0f, Ly.aq.type, E, H * HD};
        j[nj++] = {Ly.ak.q, F->xq, F->x, G.kraw, nullptr, 1.0f, Ly.ak.type, E, KV * HD};
        if (!L.v_is_k) j[nj++] = {Ly.av.q, F->xq, F->x, G.vraw, nullptr, 1.0f, Ly.av.type, E, KV * HD};
        if (!gf::mv(j, nj, s)) { err = "gemma4: the attention projections"; return false; }
        if (F->prof_on) F->mark("gem4_qkv");
        float2* cs = swa ? G.cs_swa : G.cs;
        if (il == (swa ? G.first_swa : G.first)) hp::rope_rows(swa ? G.freq_swa : G.freq, HD / 2, p, 1, cs, s);
        // (the part's one row: the ring row p % lag_ring - a full layer's ring is the context)
        const hp::Rows hr{G.qraw, 0, G.kraw, 0, L.v_is_k ? G.kraw : G.vraw, 0, Ly.q_norm, Ly.k_norm, nullptr, g.norm_eps,
                          H, KV, HD, cs, p, 1, Ly.lag_ring, Ly.kc, Ly.vc, G.qr, 0, swa ? 0 : G.kv};
        if (!hp::head_prep_rows(hr, s)) { err = "gemma4: the head prep"; return false; }
        // the attention: the part gqad::attend (flash-decode: the G heads share the K / V rows, two launches); the
        // positions p - n_swa + 1 .. p of a window layer (its ring holds them).  STRATA_GEM4_ATTEND_OLD=1: gemma4_fast's
        // attend (score / softmax / pv / combine) as before A40
        // (not with the verify window's wider rings: the old attend reads the ring's every row)
        static const bool att_old = [] { const char* v = getenv("STRATA_GEM4_ATTEND_OLD"); return v != nullptr && std::atoi(v) != 0; }() &&
                                    !gem4_window_env();
        const strata::kernels::gqad::Args da{G.qr, Ly.kc, Ly.vc, (int64_t) Ly.lag_ring, H, KV, HD, p, swa ? (int) g.n_swa : 0,
                                             1.0f, G.dpart, G.dmax, G.ao, swa ? 0 : G.kv};
        // (the old attend reads FP16 rows only: not with --kv int8's full layers)
        if (!(att_old && da.kv == 0) && !strata::kernels::gqad::attend(da, gem_cus_decode(), s)) {
            if (da.kv != 0) { err = "gemma4: the int8 cache's attention"; return false; }
            const int64_t n = swa ? std::min<int64_t>(p + 1, Ly.lag_ring) : p + 1;
            gk::attend(G.qr, Ly.kc, Ly.vc, n, H, KV, HD, 1.0f, G.att, G.ao, s);
        } else if (att_old && da.kv == 0) {
            const int64_t n = swa ? std::min<int64_t>(p + 1, Ly.lag_ring) : p + 1;
            gk::attend(G.qr, Ly.kc, Ly.vc, n, H, KV, HD, 1.0f, G.att, G.ao, s);
        }
        if (F->prof_on) F->mark("gem4_attend");
        gf::quantize_q8_1(G.ao, G.aoq, H * HD, s);
        gf::MvJob o = {Ly.out.q, G.aoq, G.ao, F->mixer, nullptr, 1.0f, Ly.out.type, H * HD, E};
        if (!gf::mv(&o, 1, s)) { err = "gemma4: the attention output"; return false; }
        if (dumps) gem_dump(s, "attn_out", il, F->mixer, E);
        gk::add_norm(state_, F->mixer, nullptr, Ly.post_norm, g.norm_eps, E, nullptr, s);
        if (dumps) gem_dump(s, "attn_post", il, state_, E);
        if (F->prof_on) F->mark("gem4_attn_out");
        // ---- the dense FFN
        gf::rms_q8(state_, nullptr, Ly.ffn_norm, g.norm_eps, E, F->x, F->xq, s);
        if (!fast_dense_ffn(il, err)) return false;
        gk::norm(F->ffn, L.post1, 1.0f, g.norm_eps, E, G.d1, s);
        if (dumps) gem_dump(s, "ffn_dense", il, G.d1, E);
        // ---- the MoE: the router's input, the experts' input
        gk::norm(state_, L.rsc, inv_sqrt_e, g.norm_eps, E, G.rx, s);
        gf::rms_q8(state_, nullptr, L.pre2, g.norm_eps, E, F->x, F->xq, s);
        if (F->prof_on) F->mark("gem4_norm");
        F->moe_rx = G.rx;
        const bool ok = fast_moe(il, pf_pending, err);
        F->moe_rx = nullptr;
        if (!ok) return false;
        gk::norm(F->ffn, L.post2, 1.0f, g.norm_eps, E, G.d2, s);
        if (dumps) gem_dump(s, "ffn_moe", il, G.d2, E);
        gk::add_norm(state_, G.d1, G.d2, L.postf, g.norm_eps, E, L.lsc, s);
        if (F->prof_on) F->mark("gem4_norm");
        if (dumps) gem_dump(s, "l_out", il, state_, E);
    }
    // the head: x = rms(R) * output_norm -> head_x / head_xq (fast_token runs the output rows and the softcap)
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "gemma4: output_norm.weight"; return false; }
    gf::rms_q8(state_, nullptr, nw->second, g.norm_eps, E, F->head_x, F->head_xq, s);
    if (F->prof_on) F->mark("gem4_head");
    if (dumps) gem_dump(s, "result_norm", 0, F->head_x, E);
    if (gk::launch_errors() != 0 || hp::launch_errors() != 0 || strata::kernels::gqad::launch_errors() != 0) {
        err = "gemma4: a kernel launch failed";
        return false;
    }
    { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("gemma4: ") + cudaGetErrorString(e); return false; } }
    return true;
}

// ---------------------------------------------------------------- the prompt path (A40)
namespace {
// the window layers' attention splits: the blocks fill the GPU twice over (gk::prompt_attn's rule), capped
constexpr int kGemSplitsMax = 16;
int gem_cus() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        return cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess ? v : 0;
    }();
    return n;
}
int gem_splits(int tn, int hd, int n_head, int n_kv) {
    const int bq = gk::prompt_attn_rows(hd, n_head, n_kv), nb = (tn + bq - 1) / bq;
    return std::max(1, std::min(kGemSplitsMax, (2 * std::max(gem_cus(), 1) + nb * n_kv - 1) / std::max(nb * n_kv, 1)));
}
struct GemCarve {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class Tp>
    Tp* take(size_t n) {
        Tp* p = base ? (Tp*) (base + off) : nullptr;
        off += (n * sizeof(Tp) + 255u) & ~(size_t) 255u;
        return p;
    }
};
// a sub-batch's mixer: q / k / v (raw), q roped, the heads' output (and FP16), the RoPE rows, the new K / V rows (FP16),
// the splits' parts
struct GemMixBufs {
    float *q, *k, *v, *qr, *ao, *part;
    uint16_t *ao16, *kn, *vn;
    float2* cs;
};
GemMixBufs gem_carve_mix(GemCarve& c, size_t tn, const Glm5Geometry& g) {
    const size_t HD = (size_t) std::max(g.head_dim, g.gem_hd_swa), H = (size_t) g.n_head;
    const size_t KVR = std::max((size_t) g.attn_head_kv * g.head_dim, (size_t) g.gem_kv_swa * g.gem_hd_swa);
    GemMixBufs b{};
    b.q = c.take<float>(tn * H * HD);
    b.k = c.take<float>(tn * KVR);
    b.v = c.take<float>(tn * KVR);
    b.qr = c.take<float>(tn * H * HD);
    b.ao = c.take<float>(tn * H * HD);
    b.ao16 = c.take<uint16_t>(tn * H * HD);
    b.kn = c.take<uint16_t>(tn * KVR);
    b.vn = c.take<uint16_t>(tn * KVR);
    b.cs = c.take<float2>(tn * HD / 2);
    b.part = c.take<float>(std::max(
        gk::prompt_attn_part_floats((int) tn, (int) H, g.gem_hd_swa, gem_splits((int) tn, g.gem_hd_swa, (int) H, g.gem_kv_swa)),
        gk::prompt_attn_part_floats((int) tn, (int) H, g.head_dim, gem_splits((int) tn, g.head_dim, (int) H, g.attn_head_kv))));
    return b;
}
// a sub-batch of the dense FFN: gate, up, the GLU's FP16
struct GemDenseBufs {
    float *dg, *du;
    uint16_t* dh16;
};
GemDenseBufs gem_carve_dense(GemCarve& c, size_t tn, const Glm5Geometry& g) {
    GemDenseBufs b{};
    b.dg = c.take<float>(tn * (size_t) g.n_ff_dense);
    b.du = c.take<float>(tn * (size_t) g.n_ff_dense);
    b.dh16 = c.take<uint16_t>(tn * (size_t) g.n_ff_dense);
    return b;
}
// Y[t][N] = X16[t][Kd] . deq(W)[N][Kd]^T (FP16 GEMMs, F32 sums), the weight decoded to FP16 in slices of io.w16
struct GemBlas {
    void* blas;
    uint16_t* w16;
    int64_t w16_elems;
};
bool gem_hgemm(const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn, const GemBlas& io,
               cudaStream_t s) {
    const cublasHandle_t blas = (cublasHandle_t) io.blas;
    const float one = 1.0f, zero = 0.0f;
    const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, io.w16_elems / Kd));
    bool ok = w.q != nullptr;
    for (int r0 = 0; ok && r0 < N; r0 += rows) {
        const int n = std::min(rows, N - r0);
        if (w.type == strata::kernels::glmf::kTypeBF16)
            gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, io.w16, (int64_t) n * Kd, s);
        else if (w.type == strata::kernels::glmf::kTypeF32)
            gb::f32_to_f16((const float*) w.q + (size_t) r0 * Kd, io.w16, (int64_t) n * Kd, s);
        else
            strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, io.w16, s);
        ok = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, io.w16, CUDA_R_16F, Kd, X16, CUDA_R_16F, ldx,
                          &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) ==
             CUBLAS_STATUS_SUCCESS;
    }
    return ok;
}
bool gem_f16_ok(const WSlot& w) {
    return w.q != nullptr && (w.type == strata::kernels::glmf::kTypeBF16 || w.type == strata::kernels::glmf::kTypeF32 ||
                              strata::kernels::dequant_bf16_supported(w.type));
}
}  // namespace

size_t gem4_prompt_bytes(const Glm5Geometry& g, size_t T) {
    GemCarve a, b;
    gem_carve_mix(a, T, g);
    gem_carve_dense(b, T, g);
    return std::max(a.off, b.off);
}

bool Glm5Model::gem4_prompt_ok(std::string& why) {
    const FastState* F = fast_;
    const Glm5Geometry& g = g_;
    static const bool env_on = [] { const char* v = getenv("STRATA_GEM4_PREFILL"); return v == nullptr || std::atoi(v) != 0; }();
    if (!env_on) { why = "STRATA_GEM4_PREFILL=0"; return false; }
    if (!gk::prompt_attn_ok(g.gem_hd_swa)) { why = "the window layers' prompt attention does not run on this device"; return false; }
    if (F == nullptr || F->gem4 == nullptr || F->gem4->att == nullptr) { why = "the token path's scratch is not allocated"; return false; }
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const auto& L = F->gem4->l[(size_t) il];
        const auto ck = [&](const WSlot& w, const char* nm) {
            if (!gem_f16_ok(w)) why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
        };
        ck(Ly.aq, "attn_q");
        ck(Ly.ak, "attn_k");
        if (!L.v_is_k) ck(Ly.av, "attn_v");
        ck(Ly.out, "attn_output");
        ck(Ly.ffn_gate, "ffn_gate");
        ck(Ly.ffn_up, "ffn_up");
        ck(Ly.ffn_down, "ffn_down");
    }
    return why.empty();
}

bool Glm5Model::gem4_prompt_mixer(int il, int64_t p0, int tn, const uint16_t* x16, float* mixer, bool skip_output,
                                  const Hy4PromptIo& io, std::string& err) {
    const GemBlas gio{io.blas, io.w16, io.w16_elems};
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    Gem4& G = *F->gem4;
    const auto& Ly = F->L[(size_t) il];
    const auto& L = G.l[(size_t) il];
    const bool swa = Ly.lag_swa;
    const int E = g.n_embd, H = g.n_head, HD = L.hd, KV = L.kv, QD = H * HD, KVD = KV * HD;
    const auto mark = [&](const char* nm) { if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s); };
    if (gem4_prompt_bytes(g, (size_t) tn) > io.uni_bytes) { err = "gemma4: the prompt's sub-batch does not fit its scratch"; return false; }
    GemCarve c{io.uni};
    GemMixBufs B = gem_carve_mix(c, (size_t) tn, g);
    bool ok = gem_hgemm(Ly.aq, QD, E, x16, E, B.q, QD, tn, gio, s) && gem_hgemm(Ly.ak, KVD, E, x16, E, B.k, KVD, tn, gio, s) &&
              (L.v_is_k || gem_hgemm(Ly.av, KVD, E, x16, E, B.v, KVD, tn, gio, s));
    if (!ok) { err = "gemma4: a prompt projection GEMM failed"; return false; }
    mark("gem4_qkv");
    hp::rope_rows(swa ? G.freq_swa : G.freq, HD / 2, p0, tn, B.cs, s);
    const float* vsrc = L.v_is_k ? B.k : B.v;
    // images (A40): the window layers' rows of an image run see the whole run (HF's "vision" bidirectional mask; the
    // full layers stay causal).  The prompt path keeps a run inside one sub-batch (gem4_sub_cut); STRATA_GEM4_IMG_BIDIR=0:
    // causal (the check)
    const int* qhi = nullptr;
    static const bool bidir = [] { const char* v = getenv("STRATA_GEM4_IMG_BIDIR"); return v == nullptr || std::atoi(v) != 0; }();
    if (swa && bidir && has_image_rows()) {
        bool any = false;
        for (int t = 0; t < tn && !any; ++t) any = is_image_pos(p0 + t);
        if (any) {
            std::vector<int> h((size_t) tn);
            for (int t = 0; t < tn; ++t) {
                const int64_t e = image_run_end(p0 + t);
                if (e >= p0 + tn || (t == 0 && image_run_start(p0) < p0)) {
                    err = "gemma4: an image's rows cross a prompt sub-batch";
                    return false;
                }
                h[(size_t) t] = (int) e;
            }
            if (G.qhi_cap < tn) {
                if (G.qhi_d != nullptr) cudaFree(G.qhi_d);
                G.qhi_d = nullptr;
                G.qhi_cap = 0;
                G.qhi_h.clear();
                if (cudaMalloc(&G.qhi_d, (size_t) std::max(tn, 1024) * sizeof(int)) != cudaSuccess) {
                    err = "gemma4: the image rows' bounds";
                    return false;
                }
                G.qhi_cap = std::max(tn, 1024);
            }
            if (h != G.qhi_h) {   // (pageable source: the copy completes before the call returns)
                cudaMemcpyAsync(G.qhi_d, h.data(), (size_t) tn * sizeof(int), cudaMemcpyHostToDevice, s);
                G.qhi_h = std::move(h);
            }
            qhi = G.qhi_d;
        }
    }
    if (swa) {
        // the chunk's K / V rows into their own buffer (row t), the attention over the ring's window + them, then the ring
        const hp::Rows hr{B.q, QD, B.k, KVD, vsrc, KVD, Ly.q_norm, Ly.k_norm, nullptr, g.norm_eps, H, KV, HD, B.cs, 0, tn,
                          (int64_t) tn, B.kn, B.vn, B.qr, QD};
        if (!hp::head_prep_rows(hr, s)) { err = "gemma4: the prompt head prep"; return false; }
        if (!gk::prompt_attn(B.qr, Ly.kc, Ly.vc, Ly.lag_ring, B.kn, B.vn, p0, p0, tn, H, KV, HD, (int) g.n_swa, 1.0f,
                             B.part, gem_splits(tn, HD, H, KV), gem_cus(), B.ao, s, 0, qhi)) {
            err = "gemma4: the window layers' prompt attention";
            return false;
        }
        gk::ring_put(B.kn, B.vn, p0, tn, Ly.lag_ring, KVD, Ly.kc, Ly.vc, s);
    } else {
        // a full layer: its rows straight into the cache (the context), then the attention over the cache (the part
        // w12::gqa_prompt_dsplit at head dim 512); STRATA_GEM4_FULL_ROWS=1: the token path's attend a row (the check)
        const hp::Rows hr{B.q, QD, B.k, KVD, vsrc, KVD, Ly.q_norm, Ly.k_norm, nullptr, g.norm_eps, H, KV, HD, B.cs, p0, tn,
                          (int64_t) Ly.lag_ring, Ly.kc, Ly.vc, B.qr, QD, G.kv};
        if (!hp::head_prep_rows(hr, s)) { err = "gemma4: the prompt head prep"; return false; }
        static const bool rows_env = [] { const char* v = getenv("STRATA_GEM4_FULL_ROWS"); return v != nullptr && std::atoi(v) != 0; }();
        const bool done = !(rows_env && G.kv == 0) &&
                          gk::prompt_attn(B.qr, Ly.kc, Ly.vc, Ly.lag_ring, nullptr, nullptr, INT64_MAX, p0, tn, H, KV, HD, 0,
                                          1.0f, B.part, gem_splits(tn, HD, H, KV), gem_cus(), B.ao, s, G.kv);
        if (!done && G.kv != 0) { err = "gemma4: the int8 cache's prompt attention"; return false; }
        if (!done)
            for (int t = 0; t < tn; ++t)
                gk::attend(B.qr + (size_t) t * QD, Ly.kc, Ly.vc, p0 + t + 1, H, KV, HD, 1.0f, G.att, B.ao + (size_t) t * QD, s);
    }
    mark(swa ? "gem4_attn_swa" : "gem4_attn_full");
    if (!skip_output) {
        gb::f32_to_f16(B.ao, B.ao16, (int64_t) tn * QD, s);
        if (!gem_hgemm(Ly.out, E, QD, B.ao16, QD, mixer, E, tn, gio, s)) { err = "gemma4: the attention output GEMM"; return false; }
        mark("gem4_attn_out");
    }
    if (gk::launch_errors() != 0 || hp::launch_errors() != 0) { err = "gemma4: a prompt kernel launch failed"; return false; }
    return true;
}

bool Glm5Model::gem4_prompt_ffn_in(int il, int T, int sub, float* R, int ldr, float* mixer, float* rx, float* x,
                                   uint16_t* x16, const Hy4PromptIo& io, std::string& err) {
    const GemBlas gio{io.blas, io.w16, io.w16_elems};
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const auto& L = F->gem4->l[(size_t) il];
    const int E = g.n_embd, FF = g.n_ff_dense;
    const auto mark = [&](const char* nm) { if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s); };
    // the attention's sandwich: R += rms(mixer) * post_attention_norm
    gk::add_norm_rows(R, ldr, mixer, nullptr, E, Ly.post_norm, g.norm_eps, E, nullptr, T, s);
    // the dense FFN on rms(R) * ffn_norm, its output post-normed into mixer's rows (d1, free until the next layer)
    gk::norm_rows(R, ldr, Ly.ffn_norm, 1.0f, g.norm_eps, E, x, E, T, s);
    gb::f32_to_f16(x, x16, (int64_t) T * E, s);
    for (int t0 = 0; t0 < T; t0 += sub) {
        const int tn = std::min(sub, T - t0);
        if (gem4_prompt_bytes(g, (size_t) tn) > io.uni_bytes) { err = "gemma4: the dense FFN's sub-batch does not fit"; return false; }
        GemCarve c{io.uni};
        GemDenseBufs B = gem_carve_dense(c, (size_t) tn, g);
        const uint16_t* xt = x16 + (size_t) t0 * E;
        if (!gem_hgemm(Ly.ffn_gate, FF, E, xt, E, B.dg, FF, tn, gio, s) || !gem_hgemm(Ly.ffn_up, FF, E, xt, E, B.du, FF, tn, gio, s)) {
            err = "gemma4: the dense FFN's GEMMs";
            return false;
        }
        gb::swiglu_f16(B.dg, B.du, B.dh16, (int64_t) tn * FF, g.lim_shexp(il), s);   // (the GELU GLU at kGeluLimit)
        if (!gem_hgemm(Ly.ffn_down, E, FF, B.dh16, FF, mixer + (size_t) t0 * E, E, tn, gio, s)) {
            err = "gemma4: the dense FFN's down GEMM";
            return false;
        }
    }
    gk::norm_rows(mixer, E, L.post1, 1.0f, g.norm_eps, E, mixer, E, T, s);
    mark("gem4_dense");
    // the MoE's inputs: the router's rx = rms(R) * ffn_gate_inp.scale / sqrt(n_embd), the experts' x = rms(R) * pre_ffw_norm_2
    gk::norm_rows(R, ldr, L.rsc, 1.0f / std::sqrt((float) E), g.norm_eps, E, rx, E, T, s);
    gk::norm_rows(R, ldr, L.pre2, 1.0f, g.norm_eps, E, x, E, T, s);
    gb::f32_to_f16(x, x16, (int64_t) T * E, s);
    mark("gem4_norm");
    if (gk::launch_errors() != 0) { err = "gemma4: a prompt kernel launch failed"; return false; }
    return true;
}

void Glm5Model::gem4_prompt_ffn_out(int il, int T, float* R, int ldr, const float* d1, float* ffn, cudaStream_t s) {
    const Glm5Geometry& g = g_;
    const auto& L = fast_->gem4->l[(size_t) il];
    const int E = g.n_embd;
    // the routed sum post-normed (d2, in place), then R = (R + rms(d1 + d2) * post_ffw_norm) * layer_output_scale
    gk::norm_rows(ffn, E, L.post2, 1.0f, g.norm_eps, E, ffn, E, T, s);
    gk::add_norm_rows(R, ldr, d1, ffn, E, L.postf, g.norm_eps, E, L.lsc, T, s);
}

// ---------------------------------------------------------------- the drafter (A40 ⑥)
// Google's Gemma 4 26B-A4B "assistant" (GGUF arch gemma4-assistant, llama.cpp src/models/gemma4-assistant.cpp; the
// MTP file beside the model's): 4 layers of width 1024 [window, window, window, full], no K / V projections - a
// window layer attends the trunk's last window layer's ring, the full layer the trunk's last full layer's cache.
//   in      xh = [token_embd_trunk[t] * sqrt(n_embd) | h] -> pre_projection (2 n_embd -> 1024); h the trunk's
//           output-normed hidden at the pending position (the window's column, or the token's head_x), later steps
//           the last step's h_next
//   layer   x = rms(R) attn_norm; q = rope(rms(q_proj x) q_norm) at pos0; m = attention over the trunk's cache rows
//           before pos0 (scale 1; a window layer the last n_swa - 1, as llama.cpp's mask for a query at pos0);
//           R += rms(o_proj m) post_attention_norm; R = (R + rms(down(gelu(gate x2) up x2)) post_ffw_norm)
//           layer_output_scale, x2 = rms(R) ffn_norm
//   out     y = rms(R) output_norm; logits = token_embd_own . y (tied, no softcap); h_next = post_projection y
// Every part is the engine's: mv, hprep::head_prep_rows (q heads only), gqad::attend, gk::add_norm, swiglu's GELU.
bool Glm5Model::gem4_mtp_ready() const {
    return fast_ != nullptr && fast_->gem4 != nullptr && fast_->gem4->mtp != nullptr;
}

bool Glm5Model::gem4_mtp_load(const std::string& path, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (F == nullptr || F->gem4 == nullptr || F->gem4->att == nullptr) { err = "gemma4 mtp: the trunk's caches are not allocated"; return false; }
    if (!gem4_window_env()) { err = "gemma4 mtp: needs the verify window (STRATA_GEM4_WINDOW=1)"; return false; }
    Gem4& G = *F->gem4;
    std::unique_ptr<strata::GgufFile> f;
    try {
        f.reset(new strata::GgufFile(path));
    } catch (const std::exception& e) {
        err = std::string("gemma4 mtp: ") + e.what();
        return false;
    }
    const auto num = [&](const char* k, double d) {
        const auto* v = f->get(std::string("gemma4-assistant.") + k);
        return v != nullptr && v->is_num() ? v->num() : d;
    };
    {
        const auto* a = f->get("general.architecture");
        if (a == nullptr || a->type != strata::MetaType::STRING || a->s != "gemma4-assistant") {
            err = "gemma4 mtp: " + path + " is not a gemma4-assistant GGUF";
            return false;
        }
    }
    auto M = std::make_unique<Gem4Mtp>();
    M->E = (int) num("embedding_length", 0);
    M->EB = (int) num("embedding_length_out", 0);
    M->FF = (int) num("feed_forward_length", 0);
    M->H = (int) num("attention.head_count", 0);
    const int nl = (int) num("block_count", 0);
    const int hd = (int) num("attention.key_length", 0), hd_swa = (int) num("attention.key_length_swa", 0);
    if (M->EB != g.n_embd || M->H != g.n_head || hd != g.head_dim || hd_swa != g.gem_hd_swa || nl <= 0 || nl > 16 ||
        M->E <= 0 || M->E % 32 != 0 || M->FF <= 0 || M->FF % 32 != 0 || (int) num("attention.sliding_window", 0) != g.n_swa) {
        err = "gemma4 mtp: " + path + " is not this model's assistant (width out " + std::to_string(M->EB) + ", heads " +
              std::to_string(M->H) + ", head dims " + std::to_string(hd) + " / " + std::to_string(hd_swa) + ")";
        return false;
    }
    std::vector<bool> pat;
    if (const auto* v = f->get("gemma4-assistant.attention.sliding_window_pattern"); v != nullptr && v->type == strata::MetaType::ARRAY)
        for (const auto& it : v->items) pat.push_back(it.u != 0);
    if ((int) pat.size() != nl) { err = "gemma4 mtp: no sliding_window_pattern for its " + std::to_string(nl) + " layers"; return false; }
    // the trunk's layers it reads: the last of each kind
    int t_swa = -1, t_full = -1;
    for (int il = g.n_layers - 1; il >= 0; --il) {
        int& t = g.gem_is_swa(il) ? t_swa : t_full;
        if (t < 0) t = il;
    }
    if (t_swa < 0 || t_full < 0) { err = "gemma4 mtp: the trunk has no window or no full layer"; return false; }
    // ---- the tensors: one arena (norms F32, widened from F16; the quantized rows as stored)
    struct Up { const strata::TensorInfo* t; Gem4Mtp::W* w; const float** f; };
    std::vector<Up> ups;
    size_t wb = 0;
    const auto need = [&](const std::string& n, int64_t n_in, int64_t n_out, Gem4Mtp::W* w, const float** fp) {
        const strata::TensorInfo* t = f->find(n);
        if (t == nullptr) { err = "gemma4 mtp: " + n + " is missing"; return false; }
        const int64_t in = (int64_t) t->shape[0], out = (int64_t) (t->elements() / t->shape[0]);
        if (in != n_in || out != n_out) {
            err = "gemma4 mtp: " + n + " is " + std::to_string(in) + " x " + std::to_string(out) + ", expected " +
                  std::to_string(n_in) + " x " + std::to_string(n_out);
            return false;
        }
        const int ty = (int) t->type;
        if (fp != nullptr) {
            if (ty != 0 && ty != 1) { err = "gemma4 mtp: " + n + " is " + t->type_name() + " (a norm: F32 / F16)"; return false; }
            wb += al((size_t) t->elements() * 4);
        } else {
            if (ty == 1 || !gf::mv_supported(ty)) { err = "gemma4 mtp: " + n + " is " + t->type_name() + ", which the GEMVs do not serve"; return false; }
            wb += al(strata::qt::row_size((strata::qt::Type) ty, in) * (size_t) out);
        }
        ups.push_back({t, w, fp});
        return true;
    };
    const int E = M->E, EB = M->EB, FF = M->FF, H = M->H;
    M->V = g.n_vocab;
    M->l.resize((size_t) nl);
    if (!need("nextn.pre_projection.weight", 2 * EB, E, &M->pre, nullptr) ||
        !need("nextn.post_projection.weight", E, EB, &M->post, nullptr) ||
        !need("token_embd.weight", E, g.n_vocab, &M->head, nullptr) ||
        !need("output_norm.weight", E, 1, nullptr, &M->out_norm))
        return false;
    for (int il = 0; il < nl; ++il) {
        Gem4Mtp::L& L = M->l[(size_t) il];
        L.swa = pat[(size_t) il];
        L.hd = L.swa ? g.gem_hd_swa : g.head_dim;
        L.kv = L.swa ? g.gem_kv_swa : g.attn_head_kv;
        L.trunk = L.swa ? t_swa : t_full;
        const std::string P = "blk." + std::to_string(il) + ".";
        if (!need(P + "attn_norm.weight", E, 1, nullptr, &L.attn_norm) || !need(P + "attn_q_norm.weight", L.hd, 1, nullptr, &L.q_norm) ||
            !need(P + "post_attention_norm.weight", E, 1, nullptr, &L.post_attn) || !need(P + "ffn_norm.weight", E, 1, nullptr, &L.ffn_norm) ||
            !need(P + "post_ffw_norm.weight", E, 1, nullptr, &L.post_ffw) || !need(P + "layer_output_scale.weight", 1, 1, nullptr, &L.lsc) ||
            !need(P + "attn_q.weight", E, (int64_t) H * L.hd, &L.q, nullptr) || !need(P + "attn_output.weight", (int64_t) H * L.hd, E, &L.o, nullptr) ||
            !need(P + "ffn_gate.weight", E, FF, &L.gate, nullptr) || !need(P + "ffn_up.weight", E, FF, &L.up, nullptr) ||
            !need(P + "ffn_down.weight", FF, E, &L.down, nullptr))
            return false;
    }
    const strata::TensorInfo* rf = f->find("rope_freqs.weight");   // (the full layer's proportional RoPE factors)
    // ---- the scratch
    const int HDm = std::max(g.head_dim, g.gem_hd_swa);
    const size_t q8 = 36;
    size_t sb = 0;
    std::vector<std::pair<void**, size_t>> take;
    const auto T = [&](void** p, size_t b) { take.push_back({p, b}); sb += al(b); };
    T((void**) &M->freq, (size_t) g.head_dim / 2 * 8);
    T((void**) &M->freq_swa, (size_t) g.gem_hd_swa / 2 * 8);
    T((void**) &M->cs, (size_t) g.head_dim / 2 * 8);
    T((void**) &M->cs_swa, (size_t) g.gem_hd_swa / 2 * 8);
    T((void**) &M->cat, (size_t) 2 * EB * 4);
    T(&M->catq, (size_t) 2 * EB / 32 * q8);
    T((void**) &M->hres, (size_t) E * 4);
    T((void**) &M->x, (size_t) E * 4);
    T(&M->xq, (size_t) E / 32 * q8);
    T((void**) &M->q, (size_t) H * HDm * 4);
    T((void**) &M->qr, (size_t) H * HDm * 4);
    T((void**) &M->ao, (size_t) H * HDm * 4);
    T(&M->aoq, (size_t) H * HDm / 32 * q8);
    T((void**) &M->mix, (size_t) E * 4);
    T((void**) &M->gt, (size_t) FF * 4);
    T((void**) &M->up, (size_t) FF * 4);
    T(&M->gq, (size_t) FF / 32 * q8);
    T((void**) &M->logits, (size_t) g.n_vocab * 4);
    T((void**) &M->tok, 64);
    void* base = nullptr;
    if (cudaMalloc(&base, wb + sb) != cudaSuccess) {
        cudaGetLastError();
        err = "gemma4 mtp: its weights and scratch (" + std::to_string((wb + sb) >> 20) + " MB) do not fit";
        return false;
    }
    cudaMemset(base, 0, wb + sb);
    uint8_t* at = (uint8_t*) base;
    std::vector<float> f32;
    for (const Up& u : ups) {
        const strata::TensorInfo* t = u.t;
        const uint8_t* src = f->tensor_data(*t);
        size_t b;
        if (u.f != nullptr) {
            f32.resize((size_t) t->elements());
            if (t->type == 1) strata::qt::traits(strata::qt::F16)->to_float(src, f32.data(), (int64_t) t->elements());
            else std::memcpy(f32.data(), src, f32.size() * 4);
            b = f32.size() * 4;
            cudaMemcpy(at, f32.data(), b, cudaMemcpyHostToDevice);
            *u.f = (const float*) at;
        } else {
            const int64_t in = (int64_t) t->shape[0], out = (int64_t) (t->elements() / t->shape[0]);
            b = strata::qt::row_size((strata::qt::Type) t->type, in) * (size_t) out;
            cudaMemcpy(at, src, b, cudaMemcpyHostToDevice);
            *u.w = Gem4Mtp::W{at, (int) t->type, (int) in, (int) out};
        }
        at += al(b);
    }
    for (auto& t : take) {
        *t.first = at;
        at += al(t.second);
    }
    // the RoPE frequencies: a window layer base_swa^(-2j / hd_swa); the full layer base^(-2j / hd) / rope_freqs[j]
    {
        const int np = g.head_dim / 2, nps = g.gem_hd_swa / 2;
        std::vector<float> ff((size_t) np, 1.0f);
        if (rf != nullptr && (int64_t) rf->elements() == np && rf->type == 0) std::memcpy(ff.data(), f->tensor_data(*rf), (size_t) np * 4);
        const double base_full = num("rope.freq_base", g.rope_base), base_swa = num("rope.freq_base_swa", g.rope_base_swa);
        std::vector<double> fr((size_t) np), fs((size_t) nps);
        for (int j = 0; j < np; ++j) fr[(size_t) j] = std::pow(base_full, -2.0 * j / (double) g.head_dim) / (double) ff[(size_t) j];
        for (int j = 0; j < nps; ++j) fs[(size_t) j] = std::pow(base_swa, -2.0 * j / (double) g.gem_hd_swa);
        cudaMemcpy(M->freq, fr.data(), (size_t) np * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(M->freq_swa, fs.data(), (size_t) nps * 8, cudaMemcpyHostToDevice);
    }
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(base);
        err = "gemma4 mtp: the upload failed";
        return false;
    }
    G.owned.push_back(base);
    M->bytes = wb + sb;
    // the chain's outputs (q35_mtp_draft / q35_mtp_step) and the pending row's h
    if (F->q35_mt_tok == nullptr) {
        if (cudaMalloc((void**) &F->q35_mt_tok, 64) != cudaSuccess ||
            cudaHostAlloc((void**) &F->q35_mt_conf_h, 256, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &F->q35_mt_conf_d, F->q35_mt_conf_h, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "gemma4 mtp: the chain's outputs did not allocate";
            return false;
        }
    }
    if (F->q35_pend_h == nullptr) {
        void* ph = nullptr;
        if (cudaMalloc(&ph, (size_t) g.n_embd * 4) != cudaSuccess) { cudaGetLastError(); err = "gemma4 mtp: the pending row"; return false; }
        G.owned.push_back(ph);
        F->q35_pend_h = (float*) ph;
    }
    if (F->mtp_logits == nullptr) F->mtp_logits = M->logits;
    if (F->mtp_tok == nullptr) F->mtp_tok = M->tok;
    std::fprintf(stderr, "gemma4 mtp: CUDA%d the assistant %s (%d layers x %d, FFN %d; %.0f MB) - its window layers read "
                         "the trunk's layer %d, its full layer the trunk's layer %d%s\n",
                 dev_, path.c_str(), nl, E, FF, (double) M->bytes / 1048576.0, t_swa, t_full,
                 G.kv == 2 ? " (int8 cache)" : "");
    G.mtp = M.release();
    return true;
}

bool Glm5Model::gem4_mtp_head(int64_t pos0, const int* tok_dev, const float* h, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    Gem4& G = *F->gem4;
    Gem4Mtp& M = *G.mtp;
    const int E = M.E, EB = M.EB, FF = M.FF, H = M.H;
    const float eps = g.norm_eps;
    if (pos0 < 1) { err = "gemma4 mtp: a draft at position 0"; return false; }
    if (F->emb_tab_d == nullptr && F->emb_q8_d == nullptr) { err = "gemma4 mtp: no device embedding table"; return false; }
    // xh = [trunk embedding * sqrt(n_embd) | h] -> q8_1 -> pre_projection
    if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, tok_dev, 1, EB, M.cat, s)) {
        err = "gemma4 mtp: the embedding row";
        return false;
    }
    gk::scale(M.cat, g.gem_emb_scale, EB, s);
    cudaMemcpyAsync(M.cat + EB, h, (size_t) EB * 4, cudaMemcpyDeviceToDevice, s);
    gf::quantize_q8_1(M.cat, M.catq, 2 * EB, s);
    {
        gf::MvJob j = {M.pre.p, M.catq, M.cat, M.hres, nullptr, 1.0f, M.pre.type, 2 * EB, E};
        if (!gf::mv(&j, 1, s)) { err = "gemma4 mtp: pre_projection"; return false; }
    }
    const bool prof = F->prof_on;   // (STRATA_GLM_PROF: the step's phases as g4m_*)
    if (prof) F->mark("g4m_start");
    if (M.cs_pos != pos0) {   // (the chain's steps share the position: its RoPE rows once)
        hp::rope_rows(M.freq, g.head_dim / 2, pos0, 1, M.cs, s);
        hp::rope_rows(M.freq_swa, g.gem_hd_swa / 2, pos0, 1, M.cs_swa, s);
        M.cs_pos = pos0;
    }
    for (const Gem4Mtp::L& L : M.l) {
        const auto& TL = F->L[(size_t) L.trunk];
        // ---- attention over the trunk's rows before pos0
        gf::rms_q8(M.hres, nullptr, L.attn_norm, eps, E, M.x, M.xq, s);
        gf::MvJob jq = {L.q.p, M.xq, M.x, M.q, nullptr, 1.0f, L.q.type, E, H * L.hd};
        if (!gf::mv(&jq, 1, s)) { err = "gemma4 mtp: q_proj"; return false; }
        const hp::Rows hr{M.q, 0, nullptr, 0, nullptr, 0, L.q_norm, nullptr, nullptr, eps, H, 0, L.hd,
                          L.swa ? M.cs_swa : M.cs, pos0, 1, 1, nullptr, nullptr, M.qr, 0, 0};
        if (!hp::head_prep_rows(hr, s)) { err = "gemma4 mtp: the q heads' prep"; return false; }
        const strata::kernels::gqad::Args da{M.qr, TL.kc, TL.vc, (int64_t) TL.lag_ring, H, L.kv, L.hd, pos0 - 1,
                                             L.swa ? (int) g.n_swa - 1 : 0, 1.0f, G.dpart, G.dmax, M.ao,
                                             L.swa ? 0 : G.kv};
        if (!strata::kernels::gqad::attend(da, gem_cus_decode(), s)) { err = "gemma4 mtp: the attention"; return false; }
        gf::quantize_q8_1(M.ao, M.aoq, H * L.hd, s);
        gf::MvJob jo = {L.o.p, M.aoq, M.ao, M.mix, nullptr, 1.0f, L.o.type, H * L.hd, E};
        if (!gf::mv(&jo, 1, s)) { err = "gemma4 mtp: o_proj"; return false; }
        gk::add_norm(M.hres, M.mix, nullptr, L.post_attn, eps, E, nullptr, s);
        if (prof) F->mark("g4m_attn");
        // ---- the GELU FFN
        gf::rms_q8(M.hres, nullptr, L.ffn_norm, eps, E, M.x, M.xq, s);
        gf::MvJob jf[2];
        jf[0] = {L.gate.p, M.xq, M.x, M.gt, nullptr, 1.0f, L.gate.type, E, FF};
        jf[1] = {L.up.p, M.xq, M.x, M.up, nullptr, 1.0f, L.up.type, E, FF};
        if (!gf::mv(jf, 2, s)) { err = "gemma4 mtp: the FFN's gate / up"; return false; }
        gf::swiglu_q8(M.gt, M.up, Glm5Geometry::kGeluLimit, FF, M.gq, s);
        gf::MvJob jd = {L.down.p, M.gq, nullptr, M.mix, nullptr, 1.0f, L.down.type, FF, E};
        if (!gf::mv(&jd, 1, s)) { err = "gemma4 mtp: the FFN's down"; return false; }
        gk::add_norm(M.hres, M.mix, nullptr, L.post_ffw, eps, E, L.lsc, s);
        if (prof) F->mark("g4m_ffn");
    }
    // ---- the head (its own tied rows) and h_next (into F->head_x: the chain's next step reads it there)
    gf::rms_q8(M.hres, nullptr, M.out_norm, eps, E, M.x, M.xq, s);
    gf::MvJob jh[2];
    jh[0] = {M.head.p, M.xq, M.x, F->mtp_logits, nullptr, 1.0f, M.head.type, E, M.V};
    jh[1] = {M.post.p, M.xq, M.x, F->head_x, nullptr, 1.0f, M.post.type, E, EB};
    if (!gf::mv(jh, 2, s)) { err = "gemma4 mtp: the head / post_projection"; return false; }
    if (prof) F->mark("g4m_head");
    if (gk::launch_errors() != 0 || hp::launch_errors() != 0 || strata::kernels::gqad::launch_errors() != 0) {
        err = "gemma4 mtp: a kernel launch failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
