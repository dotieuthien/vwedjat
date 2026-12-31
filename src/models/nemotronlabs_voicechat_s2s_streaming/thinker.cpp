// Portions derived from llama.cpp (the Mamba-2 block in ggml operations):
// Copyright (c) 2023-2026 The ggml authors
// Licensed under the MIT License.
//
// Modified for vwedjat.
//
// The LLM (the checkpoint's stt_model.llm), the network of the `thinker` stage: 56 blocks,
// each a Mamba-2 mixer, an MLP or an attention, with one embedding table and two output heads
// (text, tool calls).
//
// A call computes one position of each of its conversations. A position's input is
// E[text token before] * text_weight + a * audio_weight + E[tool token before] * func_weight,
// with a the projected encoder frame or, at a prompt position, E[prompt token]. Every block
// is x + mixer(rms_norm(x) * norm).

#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include "core/graph.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace vwedjat::nemotronlabs_voicechat_s2s_streaming {

namespace {

// added to the score of a position a conversation does not have yet
constexpr float kMasked = -1e30f;

// The attention of a call reads the first n positions of its conversations' caches, n the
// next of these sizes that holds the longest one: a graph per size, not per length.
constexpr int64_t kMinContext = 64;

std::string name_of(int slot) { return "slot " + std::to_string(slot); }

// The weight of a product and the embedding table are F32, or BF16 where the device has the
// operation: the published file keeps bfloat16 values in float32 tensors, which half the
// bytes hold. The graph adds, scales or convolves every other weight, in float32 only. A
// type left in would be an operation of the graph that no backend runs.
void check_weight_types(const LlmWeights & w, ggml_tensor * proj_w, ggml_tensor * proj_b, ggml_backend_dev_t device) {
    auto f32    = [](const ggml_tensor * t, const std::string & place) { check_f32_type(t, place); };
    auto matrix = [&](ggml_tensor * t, const std::string & place, bool table = false) { check_matrix_type(t, place, device, table); };

    matrix(w.embed, "the LLM's embedding table", /*table =*/ true);
    matrix(proj_w, "the projection of the encoder's frames");
    f32(proj_b, "the bias of the projection of the encoder's frames");
    for (size_t i = 0; i < w.layers.size(); ++i) {
        const LlmLayer & L = w.layers[i];
        const std::string block = "LLM block " + std::to_string(i) + ", ";
        f32(L.norm, block + "norm");
        switch (L.kind) {
        case 'M':
            matrix(L.in_proj, block + "in_proj");
            matrix(L.out_proj, block + "out_proj");
            f32(L.conv_w, block + "conv1d.weight");
            f32(L.conv_b, block + "conv1d.bias");
            f32(L.a_log, block + "A_log");
            f32(L.d, block + "D");
            f32(L.dt_bias, block + "dt_bias");
            f32(L.inner_norm, block + "mixer.norm");
            break;
        case '-':
            matrix(L.up, block + "up_proj");
            matrix(L.down, block + "down_proj");
            break;
        case '*':
            matrix(L.q, block + "q_proj");
            matrix(L.k, block + "k_proj");
            matrix(L.v, block + "v_proj");
            matrix(L.o, block + "o_proj");
            break;
        default:
            throw std::logic_error(std::string(kName) + ": LLM block " + std::to_string(i) + " has kind '" + L.kind + "'");
        }
    }
    f32(w.norm_f, "the LLM's final norm");
    matrix(w.lm_head, "the LLM's text head");
    matrix(w.function_head, "the LLM's tool head");
}

// t * weight, with no node for the weight of most channels.
ggml_tensor * weighted(ggml_context * ctx, ggml_tensor * t, float weight) {
    return weight == 1.0f ? t : ggml_scale(ctx, t, weight);
}

// Every position a conversation has had, for all the attention blocks. A head's keys lie a
// position after the other and its values a dimension after the other, which is how the
// products of the scores and of the mix read them.
KVGroupConfig attention_history(const Params & p, int max_positions) {
    KVGroupConfig c;
    c.name     = "attention";
    c.history  = KVHistory::Append;
    c.n_layers = std::count(p.llm_pattern.begin(), p.llm_pattern.end(), '*');
    c.n_heads  = p.attn_kv / p.attn_head_dim;
    c.head_dim = p.attn_head_dim;
    c.capacity = max_positions;
    c.type     = p.kv_cache_type;
    c.k_layout = KVLayout::DimFirst;
    c.v_layout = KVLayout::PositionFirst;
    return c;
}

} // namespace

VoiceChatThinkerKVCachePool::VoiceChatThinkerKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int max_positions)
    : KVCachePool(std::string(kName) + " thinker", device, max_slots, /*padding_slots =*/ 0, {attention_history(p, max_positions)}) {}

LlmWeights LlmWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.llm_embd, vocab = p.llm_vocab;
    const int64_t heads = p.mamba_heads, inner = p.mamba_inner, xbc = p.mamba_xbc;
    LlmWeights w;
    w.embed = ml.require("stt_model.embed_tokens.weight", {d, vocab});
    for (uint32_t i = 0; i < p.llm_layers; ++i) {
        const std::string pre = "stt_model.llm.layers." + std::to_string(i) + ".";
        auto req = [&](const char * name, std::vector<int64_t> shape) { return ml.require(pre + name, shape); };
        LlmLayer L;
        L.kind = p.llm_pattern[i];
        L.norm = req("norm.weight", {d});
        switch (L.kind) {
        case 'M':
            // in_proj gives the gate (inner), the conv's input (xbc: x, B, C) and a step size per head
            L.in_proj    = req("mixer.in_proj.weight", {d, inner + xbc + heads});
            L.conv_w     = req("mixer.conv1d.weight", {p.mamba_conv, 1, xbc});
            L.conv_b     = req("mixer.conv1d.bias", {xbc});
            L.a_log      = req("mixer.A_log", {heads});
            L.d          = req("mixer.D", {heads});
            L.dt_bias    = req("mixer.dt_bias", {heads});
            L.inner_norm = req("mixer.norm.weight", {inner});
            L.out_proj   = req("mixer.out_proj.weight", {inner, d});
            break;
        case '-':
            L.up   = req("mixer.up_proj.weight", {d, p.llm_ff});
            L.down = req("mixer.down_proj.weight", {p.llm_ff, d});
            break;
        case '*':
            L.q = req("mixer.q_proj.weight", {d, p.attn_q});
            L.k = req("mixer.k_proj.weight", {d, p.attn_kv});
            L.v = req("mixer.v_proj.weight", {d, p.attn_kv});
            L.o = req("mixer.o_proj.weight", {p.attn_q, d});
            break;
        default:
            throw std::logic_error(std::string(kName) + ": LLM layer " + std::to_string(i) + " has kind '" + L.kind +
                                   "' in the pattern " + p.llm_pattern);
        }
        w.layers.push_back(L);
    }
    w.norm_f        = ml.require("stt_model.llm.norm_f.weight", {d});
    w.lm_head       = ml.require("stt_model.lm_head.weight", {d, vocab});
    w.function_head = ml.require("stt_model.function_head.weight", {d, vocab});
    return w;
}

VoiceChatLlm::VoiceChatLlm(const Params & p, const LlmWeights & w, ggml_tensor * proj_w, ggml_tensor * proj_b, GraphRunner & gr,
                           int max_slots, int max_positions, size_t graph_bytes)
    : p_(p), w_(w), proj_w_(proj_w), proj_b_(proj_b), gr_(gr), max_slots_(max_slots), max_positions_(max_positions),
      graph_bytes_(graph_bytes) {
    if (max_slots < 1 || max_positions < 1) {
        throw std::logic_error(std::string(kName) + ": an LLM of " + std::to_string(max_slots) + " slots and " +
                               std::to_string(max_positions) + " positions");
    }
    if (w.layers.size() != p.llm_layers || p.llm_pattern.size() != p.llm_layers) {
        throw std::logic_error(std::string(kName) + ": the LLM has " + std::to_string(w.layers.size()) + " blocks of weights, its pattern " +
                               std::to_string(p.llm_pattern.size()) + ", llm_layers says " + std::to_string(p.llm_layers));
    }
    const int64_t heads = p.mamba_heads, inner = p.mamba_inner, xbc = p.mamba_xbc, groups = p.mamba_groups;
    const bool mamba = p.llm_pattern.find('M') != std::string::npos, attn = p.llm_pattern.find('*') != std::string::npos;
    if (mamba && (heads < 1 || groups < 1 || inner % heads != 0 || heads % groups != 0 || inner % groups != 0 || xbc <= inner ||
                  (xbc - inner) % (2 * groups) != 0 || p.mamba_conv < 2)) {
        throw std::logic_error(std::string(kName) + ": Mamba-2 sizes do not fit: " + std::to_string(heads) + " heads, " +
                               std::to_string(groups) + " groups, inner " + std::to_string(inner) + ", conv channels " +
                               std::to_string(xbc) + ", kernel " + std::to_string(p.mamba_conv));
    }
    if (attn && (p.attn_head_dim < 1 || p.attn_q % p.attn_head_dim != 0 || p.attn_kv % p.attn_head_dim != 0 || p.attn_kv < p.attn_head_dim ||
                 p.attn_q % p.attn_kv != 0)) {
        throw std::logic_error(std::string(kName) + ": attention sizes do not fit: queries " + std::to_string(p.attn_q) +
                               ", keys and values " + std::to_string(p.attn_kv) + ", head size " + std::to_string(p.attn_head_dim));
    }

    check_weight_types(w, proj_w, proj_b, gr.device());

    positions_.assign(size_t(max_slots), 0);
    if (attn) kv_ = std::make_unique<VoiceChatThinkerKVCachePool>(p, gr.device(), max_slots, max_positions);
    const int64_t S = max_slots, state = mamba ? (xbc - inner) / (2 * groups) : 0;
    const ggml_init_params params = {ggml_tensor_overhead() * (2 * size_t(p.llm_layers) + 1), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    int attention = 0;
    for (uint32_t l = 0; l < p.llm_layers; ++l) {
        LayerState st;
        if (w.layers[l].kind == 'M') {
            st.conv = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, (int64_t(p.mamba_conv) - 1) * xbc, S);
            st.ssm  = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, state, inner / heads, heads, S);
        } else if (w.layers[l].kind == '*') {
            st.attention = attention++;
        }
        state_.push_back(st);
    }
    if (mamba) {
        buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr.device()));
        if (!buf_) {
            ggml_free(ctx_);
            throw std::runtime_error(std::string(kName) + ": cannot allocate the Mamba-2 state of " + std::to_string(max_slots) +
                                     " conversations on " + ggml_backend_dev_name(gr.device()));
        }
        ggml_backend_buffer_clear(buf_, 0);
    }
}

VoiceChatLlm::~VoiceChatLlm() {
    for (const auto & graph : graphs_) gr_.release(graph.first);
    if (buf_) ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

void VoiceChatLlm::check_slot(int slot) const {
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error(std::string(kName) + ": " + name_of(slot) + " outside the LLM's " + std::to_string(max_slots_) + " slots");
    }
}

// The pool clears the slot's keys and values with its length. A call reads the positions its
// conversation does not have yet and gives them no weight, which holds for numbers only: what
// a conversation that overflowed left there would reach every one after it.
void VoiceChatLlm::reset_slot(int slot) {
    check_slot(slot);
    for (const LayerState & st : state_) {
        if (st.conv) ggml_backend_tensor_memset(st.conv, 0, size_t(slot) * st.conv->nb[1], st.conv->nb[1]);
        if (st.ssm) ggml_backend_tensor_memset(st.ssm, 0, size_t(slot) * st.ssm->nb[3], st.ssm->nb[3]);
    }
    if (kv_) kv_->reset(slot);
    positions_[size_t(slot)] = 0;
}

int64_t VoiceChatLlm::length(int slot) const {
    return kv_ ? kv_->length(kv_->kSelf, slot) : positions_[size_t(slot)];
}

void VoiceChatLlm::advance(int slot, int64_t n) {
    if (kv_) {
        kv_->commit(kv_->kSelf, slot, n);
    } else {
        positions_[size_t(slot)] += n;
    }
}

int VoiceChatLlm::positions(int slot) const {
    check_slot(slot);
    return int(length(slot));
}

void VoiceChatLlm::set_taps(const std::vector<int> & blocks, bool logits) {
    for (const int block : blocks) {
        if (block < -2 || block > int(p_.llm_layers)) {
            throw std::logic_error(std::string(kName) + ": a tap on block " + std::to_string(block) + ", the LLM has " +
                                   std::to_string(p_.llm_layers));
        }
    }
    for (const auto & graph : graphs_) gr_.release(graph.first); // a graph has the taps it was built with
    graphs_.clear();
    tap_blocks_ = blocks;
    tap_logits_ = logits;
    taps_.assign(blocks.size(), {});
}

const std::vector<float> & VoiceChatLlm::tap(size_t i) const {
    if (i >= taps_.size()) {
        throw std::logic_error(std::string(kName) + ": tap " + std::to_string(i) + ", the LLM has " + std::to_string(taps_.size()));
    }
    return taps_[i];
}

const std::vector<float> & VoiceChatLlm::text_logits() const { return text_logits_; }
const std::vector<float> & VoiceChatLlm::func_logits() const { return func_logits_; }

// A Mamba-2 mixer on T positions of each of B conversations (h's columns: position t of
// conversation b at t + T * b). in_proj gives the gate z, the conv's input (x, then B and C of
// every group) and a step size per head. Head h reads the B and C of group
// h / (heads / groups), which ggml_ssm_scan does itself.
ggml_tensor * VoiceChatLlm::mamba(ggml_context * ctx, const LlmLayer & L, const LayerState & st, ggml_tensor * h, const Graph & g,
                                  int64_t T, int64_t B, std::vector<ggml_tensor *> & stores) const {
    const Params & p = p_;
    const int64_t heads = p.mamba_heads, inner = p.mamba_inner, xbc = p.mamba_xbc, groups = p.mamba_groups, K = p.mamba_conv;
    const int64_t head_dim = inner / heads, state = (xbc - inner) / (2 * groups), S = max_slots_;
    const size_t  fs = sizeof(float);

    ggml_tensor * zx = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.in_proj, h), inner + xbc + heads, T, B);
    ggml_tensor * z  = ggml_view_4d(ctx, zx, head_dim, heads, T, B, size_t(head_dim) * fs, zx->nb[1], zx->nb[2], 0);
    ggml_tensor * u  = ggml_view_3d(ctx, zx, xbc, T, B, zx->nb[1], zx->nb[2], size_t(inner) * fs);
    ggml_tensor * dt = ggml_view_3d(ctx, zx, heads, T, B, zx->nb[1], zx->nb[2], size_t(inner + xbc) * fs);

    // causal conv over the last K inputs of every channel: the K - 1 kept per slot, then these T
    ggml_tensor * before = ggml_reshape_3d(ctx, ggml_get_rows(ctx, st.conv, g.slots), K - 1, xbc, B);
    ggml_tensor * window = ggml_concat(ctx, before, ggml_transpose(ctx, u), 0); // [K - 1 + T, xbc, B]
    ggml_tensor * kept   = ggml_cont(ctx, ggml_view_3d(ctx, window, K - 1, xbc, B, window->nb[1], window->nb[2], size_t(T) * window->nb[0]));
    stores.push_back(ggml_set_rows(ctx, st.conv, ggml_reshape_2d(ctx, kept, (K - 1) * xbc, B), g.slots));
    u = ggml_ssm_conv(ctx, window, ggml_reshape_2d(ctx, L.conv_w, K, xbc));    // [xbc, T, B]
    u = ggml_silu(ctx, ggml_add(ctx, u, L.conv_b));

    ggml_tensor * x  = ggml_view_4d(ctx, u, head_dim, heads, T, B, size_t(head_dim) * fs, u->nb[1], u->nb[2], 0);
    ggml_tensor * bm = ggml_view_4d(ctx, u, state, groups, T, B, size_t(state) * fs, u->nb[1], u->nb[2], size_t(inner) * fs);
    ggml_tensor * cm = ggml_view_4d(ctx, u, state, groups, T, B, size_t(state) * fs, u->nb[1], u->nb[2], size_t(inner + groups * state) * fs);
    dt = ggml_add(ctx, ggml_cont(ctx, dt), L.dt_bias); // the scan takes its softplus
    ggml_tensor * a = ggml_reshape_2d(ctx, ggml_scale(ctx, ggml_exp(ctx, L.a_log), -1.0f), 1, heads);

    // s = s * exp(dt * a) + (dt * x) B, y = s . C: every position's y, then the conversations' states after the last
    ggml_tensor * scan = ggml_ssm_scan(ctx, st.ssm, x, dt, a, bm, cm, g.slots, 1);
    const int64_t n_y = inner * T * B, n_state = state * inner;
    stores.push_back(ggml_set_rows(ctx, ggml_reshape_2d(ctx, st.ssm, n_state, S),
                                   ggml_view_2d(ctx, scan, n_state, B, size_t(n_state) * fs, size_t(n_y) * fs), g.slots));

    ggml_tensor * y = ggml_view_4d(ctx, scan, head_dim, heads, T, B, size_t(head_dim) * fs, size_t(inner) * fs, size_t(inner * T) * fs, 0);
    y = ggml_add(ctx, y, ggml_mul(ctx, x, ggml_reshape_2d(ctx, L.d, 1, heads)));
    y = ggml_swiglu_split(ctx, ggml_cont(ctx, z), y); // y * silu(z)
    // the norm is over each group's inner / groups values
    y = ggml_reshape_4d(ctx, y, inner / groups, groups, T, B);
    y = ggml_mul(ctx, ggml_rms_norm(ctx, y, p.llm_norm_eps), ggml_reshape_2d(ctx, L.inner_norm, inner / groups, groups));
    return ggml_mul_mat(ctx, L.out_proj, ggml_reshape_2d(ctx, y, inner, T * B));
}

// Attention of every position over the positions its conversation has up to it: no positional
// encoding, each key / value head serving attn_q / attn_kv consecutive query heads.
ggml_tensor * VoiceChatLlm::attention(ggml_context * ctx, const LlmLayer & L, const LayerState & st, ggml_tensor * h, const Graph & g,
                                      int64_t T, int64_t B, std::vector<ggml_tensor *> & stores) const {
    const Params & p = p_;
    const int64_t dim = p.attn_head_dim, q_heads = p.attn_q / dim;

    // a position's queries, a head after the other, become a head's queries, a position after the other
    ggml_tensor * q = ggml_mul_mat(ctx, L.q, h);
    q = T == 1 ? ggml_reshape_4d(ctx, q, dim, 1, q_heads, B)
               : ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, q, dim, q_heads, T, B), 0, 2, 1, 3)); // [dim, T, q_heads, B]
    // the positions go into the cache first, then the conversations' first n_ctx are read as they lie:
    // [dim, n_ctx, kv_heads, B] keys and [n_ctx, dim, kv_heads, B] values
    const KVPair now = kv_->write(ctx, g.next, st.attention, {ggml_mul_mat(ctx, L.k, h), ggml_mul_mat(ctx, L.v, h)});
    stores.push_back(now.k);
    stores.push_back(now.v);
    const KVPair all = kv_->read(ctx, g.past, now);

    // the products repeat a key / value head over its query heads
    ggml_tensor * scores = ggml_scale(ctx, ggml_mul_mat(ctx, all.k, q), 1.0f / std::sqrt(float(dim)));   // [n_ctx, T, q_heads, B]
    scores = ggml_soft_max(ctx, ggml_add(ctx, scores, g.mask));
    ggml_tensor * mixed = ggml_mul_mat(ctx, all.v, scores);                                               // [dim, T, q_heads, B]
    if (T != 1) mixed = ggml_cont(ctx, ggml_permute(ctx, mixed, 0, 2, 1, 3));                             // [dim, q_heads, T, B]
    return ggml_mul_mat(ctx, L.o, ggml_reshape_2d(ctx, mixed, p.attn_q, T * B));
}

// The graph of T positions of each of B conversations whose attention reads n_ctx positions:
// built once per shape and kept while the runner still holds it. Without the heads it only
// leaves the conversations' state behind.
void VoiceChatLlm::build(int64_t T, int64_t B, int64_t n_ctx, bool heads, uint64_t key) {
    const Params & p = p_;
    const int64_t N = T * B;
    // room for every tensor of the graph: ggml aborts past the limit
    ggml_context * ctx = gr_.begin(key, 256 + 64 * size_t(p.llm_layers));
    Graph g;
    g.enc       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.enc.n_embd, N);
    g.is_audio  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N);
    g.is_prompt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N);
    g.text_prev = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    g.func_prev = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    g.prompt    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    // an input no block reads gets no memory: only what the pattern's blocks use
    if (p.llm_pattern.find('M') != std::string::npos) g.slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    if (kv_) {
        g.past = kv_->read_rows(ctx, kv_->kSelf, B, n_ctx);
        g.next = kv_->write_rows(ctx, kv_->kSelf, B, T);
        g.mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_ctx, T, 1, B);
    }
    for (ggml_tensor * t : {g.enc, g.is_audio, g.is_prompt, g.text_prev, g.func_prev, g.prompt, g.slots, g.mask}) {
        if (t) ggml_set_input(t);
    }
    if (heads) g.taps.assign(tap_blocks_.size(), nullptr);
    auto tap = [&](int block, ggml_tensor * t) {
        for (size_t i = 0; i < g.taps.size(); ++i) {
            if (tap_blocks_[i] != block) continue;
            ggml_set_output(t);
            g.taps[i] = t;
        }
    };
    std::vector<ggml_tensor *> stores; // what the graph writes into the conversations' state

    // A column is a frame or a prompt token; the other one is multiplied by zero, which adds nothing.
    ggml_tensor * frame = ggml_add(ctx, ggml_mul_mat(ctx, proj_w_, g.enc), proj_b_); // [llm_embd, N]
    tap(-2, frame);
    ggml_tensor * a = ggml_add(ctx, ggml_mul(ctx, frame, g.is_audio), ggml_mul(ctx, ggml_get_rows(ctx, w_.embed, g.prompt), g.is_prompt));
    ggml_tensor * x = ggml_add(ctx, weighted(ctx, ggml_get_rows(ctx, w_.embed, g.text_prev), p.text_weight), weighted(ctx, a, p.audio_weight));
    x = ggml_add(ctx, x, weighted(ctx, ggml_get_rows(ctx, w_.embed, g.func_prev), p.func_weight));
    tap(-1, x);

    for (uint32_t l = 0; l < p.llm_layers; ++l) {
        const LlmLayer & L = w_.layers[l];
        ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, x, p.llm_norm_eps), L.norm);
        switch (L.kind) {
        case 'M': h = mamba(ctx, L, state_[l], h, g, T, B, stores); break;
        case '-': h = ggml_mul_mat(ctx, L.down, ggml_sqr(ctx, ggml_relu(ctx, ggml_mul_mat(ctx, L.up, h)))); break;
        case '*': h = attention(ctx, L, state_[l], h, g, T, B, stores); break;
        default:
            throw std::logic_error(std::string(kName) + ": LLM layer " + std::to_string(l) + " has kind '" + L.kind + "'");
        }
        x = ggml_add(ctx, x, h);
        tap(int(l), x);
    }
    if (heads) {
        x = ggml_mul(ctx, ggml_rms_norm(ctx, x, p.llm_norm_eps), w_.norm_f);
        tap(int(p.llm_layers), x);
        g.text = ggml_mul_mat(ctx, w_.lm_head, x);       // [llm_vocab, N]
        g.func = ggml_mul_mat(ctx, w_.function_head, x);
        if (!tap_logits_) {
            g.text = ggml_argmax(ctx, g.text);
            g.func = ggml_argmax(ctx, g.func);
        }
        ggml_set_output(g.text);
        ggml_set_output(g.func);
        g.gf = gr_.graph(g.text);
        ggml_build_forward_expand(g.gf, g.func);
    } else {
        // what follows the last block that keeps a state is not computed
        g.gf = gr_.graph(stores.empty() ? x : stores.back());
    }
    for (ggml_tensor * t : g.taps) ggml_build_forward_expand(g.gf, t);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(g.gf, t);
    gr_.alloc(g.gf);
    g.generation = gr_.generation(key);
    graphs_[key] = std::move(g);

    // every shape keeps its memory: give back that of the shapes used longest ago
    for (;;) {
        size_t total = 0;
        auto oldest = graphs_.end();
        for (auto it = graphs_.begin(); it != graphs_.end(); ++it) {
            total += gr_.bytes(it->first);
            if (it->first != key && (oldest == graphs_.end() || it->second.used < oldest->second.used)) oldest = it;
        }
        if (total <= graph_bytes_ || oldest == graphs_.end()) break;
        gr_.release(oldest->first);
        graphs_.erase(oldest);
    }
}

void VoiceChatLlm::check_token(int32_t token, int slot) const {
    if (token < 0 || token >= int64_t(p_.llm_vocab)) {
        throw std::logic_error(std::string(kName) + ": token " + std::to_string(token) + " for " + name_of(slot) +
                               ", the LLM's vocabulary has " + std::to_string(p_.llm_vocab));
    }
}

// The graph of the next T positions of each of the slots' conversations, with its inputs set:
// columns[t + T * b] is position t of slots[b].
VoiceChatLlm::Graph & VoiceChatLlm::prepare(int64_t T, const std::vector<int> & slots, const std::vector<LlmInput> & columns, bool heads) {
    const Params & p = p_;
    const int64_t B = int64_t(slots.size()), n_enc = p.enc.n_embd;
    int64_t longest = 0;
    for (const int slot : slots) longest = std::max<int64_t>(longest, length(slot) + T);
    int64_t n_ctx = kMinContext;
    while (n_ctx < longest) n_ctx *= 2;
    n_ctx = std::min<int64_t>(n_ctx, max_positions_);
    const uint64_t key = (uint64_t(heads) << 63) | (uint64_t(n_ctx) << 32) | (uint64_t(T) << 16) | uint64_t(B);
    {
        const auto it = graphs_.find(key);
        if (it == graphs_.end() || it->second.generation != gr_.generation(key)) build(T, B, n_ctx, heads, key);
    }
    Graph & g = graphs_.at(key);
    g.used    = ++calls_;

    const size_t n = columns.size();
    std::vector<float>   enc(size_t(n_enc) * n, 0.0f), is_audio(n), is_prompt(n), mask(size_t(n_ctx) * n, kMasked);
    std::vector<int32_t> text_prev(n), func_prev(n), prompt(n);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            const size_t     col  = size_t(t + T * b);
            const LlmInput & item = columns[col];
            const int64_t    at   = length(slots[size_t(b)]) + t;
            if (item.enc) std::copy(item.enc, item.enc + n_enc, enc.begin() + std::ptrdiff_t(col) * n_enc);
            is_audio[col]  = item.enc ? 1.0f : 0.0f;
            is_prompt[col] = item.enc ? 0.0f : 1.0f;
            text_prev[col] = item.text_prev;
            func_prev[col] = item.func_prev;
            prompt[col]    = item.enc ? 0 : item.prompt;
            for (int64_t j = 0; j <= at; ++j) mask[col * size_t(n_ctx) + size_t(j)] = 0.0f; // its own and the ones before
        }
    }
    // every input, every call: the graph's memory is reused once an input has been consumed
    const auto set = [](ggml_tensor * t, const void * data) {
        if (t) ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
    };
    set(g.enc, enc.data());
    set(g.is_audio, is_audio.data());
    set(g.is_prompt, is_prompt.data());
    set(g.text_prev, text_prev.data());
    set(g.func_prev, func_prev.data());
    set(g.prompt, prompt.data());
    set(g.slots, slots.data());
    set(g.mask, mask.data());
    if (kv_) {
        kv_->set_rows(g.past, slots);
        kv_->set_rows(g.next, slots);
    }
    return g;
}

void VoiceChatLlm::step(const std::vector<LlmInput> & items, std::vector<LlmOutput> & out) {
    metrics::Span span("llm");
    const Params & p = p_;
    const int64_t B = int64_t(items.size()), vocab = p.llm_vocab, d = p.llm_embd;
    if (B < 1 || B > max_slots_) {
        throw std::logic_error(std::string(kName) + ": an LLM call of " + std::to_string(B) + " items, the LLM has " +
                               std::to_string(max_slots_) + " slots");
    }
    // everything is checked before anything is written
    std::vector<bool> taken(size_t(max_slots_), false);
    std::vector<int>  slots;
    for (const LlmInput & item : items) {
        check_slot(item.slot);
        if (taken[size_t(item.slot)]) throw std::logic_error(std::string(kName) + ": " + name_of(item.slot) + " is in the LLM call twice");
        taken[size_t(item.slot)] = true;
        slots.push_back(item.slot);
        if ((item.enc == nullptr) == (item.prompt < 0)) {
            throw std::logic_error(std::string(kName) + ": " + name_of(item.slot) + " is given " +
                                   (item.enc ? "a frame and prompt token " + std::to_string(item.prompt) : "neither a frame nor a prompt token"));
        }
        for (const int32_t token : {item.text_prev, item.func_prev, item.enc ? 0 : item.prompt}) check_token(token, item.slot);
    }
    for (const LlmInput & item : items) {
        for (int64_t i = 0; item.enc && i < int64_t(p.enc.n_embd); ++i) {
            if (!std::isfinite(item.enc[i])) {
                throw std::runtime_error(std::string(kName) + ": value " + std::to_string(i) + " of the frame for " + name_of(item.slot) +
                                         " is " + std::to_string(item.enc[i]) + ", not a number the LLM can read");
            }
        }
        if (length(item.slot) >= max_positions_) {
            throw std::runtime_error(std::string(kName) + ": the conversation in " + name_of(item.slot) + " has " +
                                     std::to_string(length(item.slot)) + " positions, the LLM keeps " + std::to_string(max_positions_));
        }
    }

    Graph & g = prepare(1, slots, items, /*heads =*/ true);
    gr_.compute(g.gf);
    for (const LlmInput & item : items) advance(item.slot, 1);

    const size_t n = items.size();
    out.assign(n, LlmOutput{});
    if (tap_logits_) {
        text_logits_.resize(size_t(vocab) * n);
        func_logits_.resize(size_t(vocab) * n);
        ggml_backend_tensor_get(g.text, text_logits_.data(), 0, ggml_nbytes(g.text));
        ggml_backend_tensor_get(g.func, func_logits_.data(), 0, ggml_nbytes(g.func));
        for (int64_t b = 0; b < B; ++b) { // the first of equal logits, as the graph's argmax
            const auto text = text_logits_.begin() + std::ptrdiff_t(b * vocab), func = func_logits_.begin() + std::ptrdiff_t(b * vocab);
            out[size_t(b)].text = int32_t(std::max_element(text, text + std::ptrdiff_t(vocab)) - text);
            out[size_t(b)].func = int32_t(std::max_element(func, func + std::ptrdiff_t(vocab)) - func);
        }
    } else {
        std::vector<int32_t> text(n), func(n);
        ggml_backend_tensor_get(g.text, text.data(), 0, ggml_nbytes(g.text));
        ggml_backend_tensor_get(g.func, func.data(), 0, ggml_nbytes(g.func));
        for (int64_t b = 0; b < B; ++b) out[size_t(b)] = LlmOutput{text[size_t(b)], func[size_t(b)]};
    }
    for (size_t i = 0; i < g.taps.size(); ++i) {
        taps_[i].resize(size_t(d) * n);
        ggml_backend_tensor_get(g.taps[i], taps_[i].data(), 0, ggml_nbytes(g.taps[i]));
    }
}

// The tokens before a prompt position are PAD: nothing is predicted at the one before it.
void VoiceChatLlm::prefill(int slot, const int32_t * tokens, int n) {
    metrics::Span span("llm_prefill");
    check_slot(slot);
    if (n < 1 || tokens == nullptr) {
        throw std::logic_error(std::string(kName) + ": a prefill of " + std::to_string(n) + " prompt tokens for " + name_of(slot));
    }
    for (int t = 0; t < n; ++t) check_token(tokens[t], slot);
    check_token(p_.pad_id, slot);
    if (length(slot) + n > max_positions_) {
        throw std::runtime_error(std::string(kName) + ": " + std::to_string(n) + " prompt tokens after the " +
                                 std::to_string(length(slot)) + " positions of the conversation in " + name_of(slot) +
                                 ", the LLM keeps " + std::to_string(max_positions_));
    }
    std::vector<LlmInput> columns(size_t(n), LlmInput{slot, nullptr, -1, p_.pad_id, p_.pad_id});
    for (int t = 0; t < n; ++t) columns[size_t(t)].prompt = tokens[t];
    Graph & g = prepare(n, {slot}, columns, /*heads =*/ false);
    gr_.compute(g.gf);
    advance(slot, n);
}

} // namespace vwedjat::nemotronlabs_voicechat_s2s_streaming
