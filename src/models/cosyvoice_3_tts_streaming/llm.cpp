// Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
//               2025 Alibaba Inc (authors: Xiang Lyu, Yabin Li, Qihua, Shengqiang Li)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Speech-token LLM: Qwen2 over [sos, prompt text + text, task_id, prompt speech tokens],
// then one speech token per decode step (CosyVoice3LM.inference).
//
// Every token of a batch, prefill or decode, goes through the projections and the MLP
// together; attention runs per item over its slot's cache. A decode step first feeds
// the slot's last sampled token, then samples the next one from its logits; the first
// decode step samples from the logits the prompt's last token left.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

LlmWeights LlmWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t d = p.n_embd, kv = int64_t(p.head_dim()) * p.n_head_kv, ff = p.n_ff;
    LlmWeights w;
    w.embed_text   = ml.require("llm.embed_text.weight", {d, p.n_text_vocab});
    w.embed_speech = ml.require("llm.embed_speech.weight", {d, p.n_speech_embd});
    for (uint32_t i = 0; i < p.n_layer; ++i) {
        const std::string l = "llm.layers." + std::to_string(i) + ".";
        LlmLayer L;
        L.attn_norm = ml.require(l + "input_layernorm.weight", {d});
        L.wq        = ml.require(l + "self_attn.q_proj.weight", {d, d});
        L.bq        = ml.require(l + "self_attn.q_proj.bias", {d});
        L.wk        = ml.require(l + "self_attn.k_proj.weight", {d, kv});
        L.bk        = ml.require(l + "self_attn.k_proj.bias", {kv});
        L.wv        = ml.require(l + "self_attn.v_proj.weight", {d, kv});
        L.bv        = ml.require(l + "self_attn.v_proj.bias", {kv});
        L.wo        = ml.require(l + "self_attn.o_proj.weight", {d, d});
        L.ffn_norm  = ml.require(l + "post_attention_layernorm.weight", {d});
        L.w_gate    = ml.require(l + "mlp.gate_proj.weight", {d, ff});
        L.w_up      = ml.require(l + "mlp.up_proj.weight", {d, ff});
        L.w_down    = ml.require(l + "mlp.down_proj.weight", {ff, d});
        w.layers.push_back(L);
    }
    w.norm = ml.require("llm.norm.weight", {d});
    w.head = ml.require("llm.head.weight", {d, p.n_speech_embd});
    return w;
}

Llm::Llm(const Shared & s, GraphRunner & gr, int max_slots) : s_(s), gr_(gr), slots_(size_t(max_slots)) {
    const Params & p = s.p;
    const int64_t hd = p.head_dim();

    ggml_init_params ip = {ggml_tensor_overhead() * 2 * p.n_layer + 1024, nullptr, true};
    cache_ctx_ = ggml_init(ip);
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        k_cache_.push_back(ggml_new_tensor_4d(cache_ctx_, GGML_TYPE_F16, hd, kMaxContext, p.n_head_kv, max_slots));
        v_cache_.push_back(ggml_new_tensor_4d(cache_ctx_, GGML_TYPE_F16, kMaxContext, hd, p.n_head_kv, max_slots));
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(s.device);
    cache_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(cache_ctx_, buft);
    if (!cache_buf_) {
        throw std::runtime_error("cosyvoice-3-tts-streaming: cannot allocate the LLM's KV cache for " +
                                 std::to_string(max_slots) + " slots on " + ggml_backend_dev_name(s.device));
    }
    ggml_backend_buffer_clear(cache_buf_, 0);
    for (int i = 0; i < max_slots; ++i) reset_slot(i);
}

Llm::~Llm() {
    if (cache_buf_) ggml_backend_buffer_free(cache_buf_);
    if (cache_ctx_) ggml_free(cache_ctx_);
}

void Llm::reset_slot(int slot) {
    Slot & st = slots_.at(size_t(slot));
    const auto rng = st.rng;
    st = Slot{};
    st.rng = rng;
}

std::vector<int32_t> Llm::forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) {
    const Params & p = s_.p;
    const int n_items = int(batch.items.size());
    std::vector<int32_t> out(size_t(n_items), -1);

    std::vector<Row> rows;
    const size_t n = static_cast<size_t>(n_items);
    std::vector<int>  last_row(n, -1), item_slot(n, 0);
    std::vector<bool> sample_now(n, false);

    for (int i = 0; i < n_items; ++i) {
        const BatchItem & item = batch.items[size_t(i)];
        Slot & st = slots_.at(size_t(item.slot));
        item_slot[size_t(i)] = item.slot;
        if (item.phase == Phase::Prefill) {
            const std::vector<int32_t> & units = inputs[size_t(i)].tokens;
            size_t first = 0;
            if (!st.header_read && !units.empty()) {
                const int n_text = units[0];
                if (n_text <= 0) {
                    throw std::runtime_error("cosyvoice-3-tts-streaming: LLM input says " + std::to_string(n_text) +
                                             " text tokens to speak, expected at least 1");
                }
                st.min_len     = int(float(n_text) * p.min_token_text_ratio);
                st.max_len     = int(float(n_text) * p.max_token_text_ratio);
                st.header_read = true;
                first          = 1;
            }
            for (size_t u = first; u < units.size(); ++u) {
                const int32_t id = units[u];
                if (id < 0 || uint32_t(id) >= p.n_text_vocab + p.n_speech_embd) {
                    throw std::runtime_error("cosyvoice-3-tts-streaming: LLM input id " + std::to_string(id) +
                                             ", expected < " + std::to_string(p.n_text_vocab + p.n_speech_embd));
                }
                rows.push_back({i, item.slot, id, st.n_kv + int(u - first)});
            }
            const int n_new = int(units.size() - first);
            if (st.n_kv + n_new > kMaxContext) {
                throw std::runtime_error("cosyvoice-3-tts-streaming: LLM prompt of " + std::to_string(st.n_kv + n_new) +
                                         " tokens, the context holds " + std::to_string(kMaxContext));
            }
            if (n_new > 0) last_row[size_t(i)] = int(rows.size()) - 1;
        } else {
            if (st.logits.empty()) {
                throw std::logic_error("cosyvoice-3-tts-streaming: decode step for slot " + std::to_string(item.slot) +
                                       " before its prompt");
            }
            sample_now[size_t(i)] = true;
            if (st.pending >= 0) {
                if (st.n_kv + 1 > kMaxContext) {
                    out[size_t(i)] = kEnd; // context full: the request ends here
                    sample_now[size_t(i)] = false;
                    continue;
                }
                rows.push_back({i, item.slot, LlmInput::speech(p, st.pending), st.n_kv});
                last_row[size_t(i)] = int(rows.size()) - 1;
            }
        }
    }

    if (!rows.empty()) run(rows, last_row, item_slot);

    for (int i = 0; i < n_items; ++i) {
        if (!sample_now[size_t(i)]) continue;
        Slot & st = slots_.at(size_t(item_slot[size_t(i)]));
        if (int(st.generated.size()) >= st.max_len) {
            out[size_t(i)] = kEnd;
            continue;
        }
        const int32_t token = sample(st);
        if (uint32_t(token) >= p.speech_vocab_size) {
            out[size_t(i)] = kEnd;
            st.pending     = -1;
            continue;
        }
        st.generated.push_back(token);
        st.pending     = token;
        out[size_t(i)] = token;
    }
    return out;
}

// One graph for the rows of the batch: every row through the projections and the MLP
// together, attention per item over its slot's cache. Writes the new K / V into the
// cache and the logits of each item's last row into its slot.
// TODO: decode items in one attention over padded slots, and graphs kept per batch shape
// (GraphRunner keys) so that CUDA replays them; the graph is rebuilt at every step now.
void Llm::run(const std::vector<Row> & rows, const std::vector<int> & last_row_of_item,
              const std::vector<int> & slots_of_item) {
    metrics::Span span("llm");
    const Params &     p  = s_.p;
    const LlmWeights & w  = s_.llm;
    const int64_t      T  = int64_t(rows.size());
    const int64_t      d  = p.n_embd, hd = p.head_dim(), nh = p.n_head, nkv = p.n_head_kv;
    const int64_t      V  = p.n_speech_embd;

    // items with rows, in batch order: [first row, n rows)
    struct Seg { int item, slot, first, n, n_past; };
    std::vector<Seg> segs;
    for (int r = 0; r < int(T); ++r) {
        if (segs.empty() || segs.back().item != rows[size_t(r)].item) {
            segs.push_back({rows[size_t(r)].item, rows[size_t(r)].slot, r, 0, rows[size_t(r)].pos});
        }
        segs.back().n++;
    }

    // graph nodes: per layer ~20 for all rows plus ~16 per item
    const size_t max_nodes = 256 + size_t(p.n_layer) * (32 + 24 * segs.size());
    ggml_context * ctx = gr_.begin(0, max_nodes);

    ggml_tensor * text_ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * speech_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * is_speech  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
    ggml_tensor * pos        = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * out_rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(segs.size()));
    for (ggml_tensor * t : {text_ids, speech_ids, is_speech, pos, out_rows}) ggml_set_input(t);
    // causal mask per item, {n_past + n, n}: row i sees the cache up to n_past + i
    std::vector<ggml_tensor *> masks;
    for (const Seg & sg : segs) {
        masks.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sg.n_past + sg.n, sg.n));
        ggml_set_input(masks.back());
    }

    // the two tables give each row its embedding: is_speech picks one
    ggml_tensor * e_text   = ggml_get_rows(ctx, w.embed_text, text_ids);
    ggml_tensor * e_speech = ggml_get_rows(ctx, w.embed_speech, speech_ids);
    ggml_tensor * x = ggml_add(ctx, e_text, ggml_mul(ctx, ggml_sub(ctx, e_speech, e_text), is_speech));

    // Nodes run in the order they enter the graph: each layer's cache writes enter it
    // before the attention that reads the cache, which a view does not tell ggml.
    ggml_cgraph * gf = nullptr;
    auto expand = [&](ggml_tensor * t) {
        if (!gf) gf = gr_.graph(t);
        else ggml_build_forward_expand(gf, t);
    };

    const float scale = 1.0f / std::sqrt(float(hd));
    for (uint32_t l = 0; l < p.n_layer; ++l) {
        const LlmLayer & L = w.layers[l];
        ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, x, p.rms_norm_eps), L.attn_norm);

        ggml_tensor * q = ggml_add(ctx, ggml_mul_mat(ctx, L.wq, h), L.bq);
        ggml_tensor * k = ggml_add(ctx, ggml_mul_mat(ctx, L.wk, h), L.bk);
        ggml_tensor * v = ggml_add(ctx, ggml_mul_mat(ctx, L.wv, h), L.bv);
        q = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, q, hd, nh, T), pos, nullptr, int(hd), GGML_ROPE_TYPE_NEOX, 0,
                          p.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, ggml_reshape_3d(ctx, k, hd, nkv, T), pos, nullptr, int(hd), GGML_ROPE_TYPE_NEOX, 0,
                          p.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        v = ggml_reshape_3d(ctx, v, hd, nkv, T);

        ggml_tensor * kc = k_cache_[l];
        ggml_tensor * vc = v_cache_[l];
        for (const Seg & sg : segs) {
            const int64_t n = sg.n;
            ggml_tensor * k_new = ggml_view_3d(ctx, k, hd, nkv, n, k->nb[1], k->nb[2], size_t(sg.first) * k->nb[2]);
            ggml_tensor * v_new = ggml_view_3d(ctx, v, hd, nkv, n, v->nb[1], v->nb[2], size_t(sg.first) * v->nb[2]);
            // the slot's cache at n_past: K as {hd, n, nkv}, V transposed as {n, hd, nkv}
            ggml_tensor * k_dst = ggml_view_3d(ctx, kc, hd, n, nkv, kc->nb[1], kc->nb[2],
                                               size_t(sg.slot) * kc->nb[3] + size_t(sg.n_past) * kc->nb[1]);
            ggml_tensor * v_dst = ggml_view_3d(ctx, vc, n, hd, nkv, vc->nb[1], vc->nb[2],
                                               size_t(sg.slot) * vc->nb[3] + size_t(sg.n_past) * vc->nb[0]);
            expand(ggml_cpy(ctx, ggml_permute(ctx, k_new, 0, 2, 1, 3), k_dst));
            expand(ggml_cpy(ctx, ggml_permute(ctx, v_new, 1, 2, 0, 3), v_dst));
        }

        ggml_tensor * attn = nullptr;
        for (size_t j = 0; j < segs.size(); ++j) {
            const Seg & sg = segs[j];
            const int64_t n = sg.n, n_ctx = sg.n_past + n;
            ggml_tensor * q_it = ggml_view_3d(ctx, q, hd, nh, n, q->nb[1], q->nb[2], size_t(sg.first) * q->nb[2]);
            ggml_tensor * K  = ggml_view_3d(ctx, kc, hd, n_ctx, nkv, kc->nb[1], kc->nb[2], size_t(sg.slot) * kc->nb[3]);
            ggml_tensor * Vt = ggml_view_3d(ctx, vc, n_ctx, hd, nkv, vc->nb[1], vc->nb[2], size_t(sg.slot) * vc->nb[3]);

            // heads share a KV head in groups of nh / nkv: mul_mat broadcasts over dim 2
            ggml_tensor * Q  = ggml_permute(ctx, q_it, 0, 2, 1, 3);                 // {hd, n, nh}
            ggml_tensor * kq = ggml_mul_mat(ctx, K, Q);                             // {n_ctx, n, nh}
            kq = ggml_soft_max_ext(ctx, kq, masks[j], scale, 0.0f);
            ggml_tensor * o = ggml_mul_mat(ctx, Vt, kq);                            // {hd, n, nh}
            o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), d, n);
            attn = attn ? ggml_concat(ctx, attn, o, 1) : o;
        }
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, L.wo, attn));

        h = ggml_mul(ctx, ggml_rms_norm(ctx, x, p.rms_norm_eps), L.ffn_norm);
        ggml_tensor * g = ggml_silu(ctx, ggml_mul_mat(ctx, L.w_gate, h));
        h = ggml_mul_mat(ctx, L.w_down, ggml_mul(ctx, g, ggml_mul_mat(ctx, L.w_up, h)));
        x = ggml_add(ctx, x, h);
    }

    ggml_tensor * last   = ggml_get_rows(ctx, x, out_rows);
    ggml_tensor * logits = ggml_mul_mat(ctx, w.head, ggml_mul(ctx, ggml_rms_norm(ctx, last, p.rms_norm_eps), w.norm));
    ggml_set_output(logits);
    expand(logits);
    gr_.alloc(gf);

    const size_t nt = static_cast<size_t>(T);
    std::vector<int32_t> tid(nt), sid(nt), ps(nt);
    std::vector<float>   sel(nt);
    for (size_t r = 0; r < nt; ++r) {
        const int32_t id = rows[r].id;
        const bool speech = uint32_t(id) >= p.n_text_vocab;
        tid[r] = speech ? 0 : id;
        sid[r] = speech ? id - int32_t(p.n_text_vocab) : 0;
        sel[r] = speech ? 1.0f : 0.0f;
        ps[r]  = rows[r].pos;
    }
    std::vector<int32_t> last_rows;
    for (const Seg & sg : segs) last_rows.push_back(last_row_of_item[size_t(sg.item)]);
    ggml_backend_tensor_set(text_ids, tid.data(), 0, ggml_nbytes(text_ids));
    ggml_backend_tensor_set(speech_ids, sid.data(), 0, ggml_nbytes(speech_ids));
    ggml_backend_tensor_set(is_speech, sel.data(), 0, ggml_nbytes(is_speech));
    ggml_backend_tensor_set(pos, ps.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(out_rows, last_rows.data(), 0, ggml_nbytes(out_rows));
    for (size_t j = 0; j < segs.size(); ++j) {
        const int64_t n_ctx = segs[j].n_past + segs[j].n;
        std::vector<float> m(size_t(n_ctx * segs[j].n), 0.0f);
        for (int64_t i = 0; i < segs[j].n; ++i) {
            for (int64_t c = segs[j].n_past + i + 1; c < n_ctx; ++c) m[size_t(i * n_ctx + c)] = -INFINITY;
        }
        ggml_backend_tensor_set(masks[j], m.data(), 0, ggml_nbytes(masks[j]));
    }
    gr_.compute(gf);

    std::vector<float> all(size_t(V) * segs.size());
    ggml_backend_tensor_get(logits, all.data(), 0, ggml_nbytes(logits));
    for (size_t j = 0; j < segs.size(); ++j) {
        Slot & st = slots_.at(size_t(slots_of_item[size_t(segs[j].item)]));
        st.logits.assign(all.begin() + std::ptrdiff_t(j * size_t(V)), all.begin() + std::ptrdiff_t((j + 1) * size_t(V)));
        st.n_kv = segs[j].n_past + segs[j].n;
        st.pending = -1;
    }
}

namespace {

// multinomial over unnormalized weights
size_t draw(const std::vector<double> & weights, std::mt19937_64 & rng) {
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    const double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    double acc = 0.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        acc += weights[i];
        if (u < acc) return i;
    }
    return weights.size() - 1;
}

std::vector<double> softmax(const std::vector<float> & x) {
    const float m = *std::max_element(x.begin(), x.end());
    std::vector<double> e(x.size());
    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) sum += e[i] = std::exp(double(x[i]) - m);
    for (double & v : e) v /= sum;
    return e;
}

} // namespace

// ras_sampling: nucleus sampling (top_p, top_k), and when its pick already appears
// tau_r * win_size times among the last win_size tokens, a draw from the whole
// distribution without it. Before min_len only the eos row (speech_vocab_size) is
// masked, as in the reference: the other special rows still stop generation.
int32_t Llm::sample(Slot & st) {
    const Params & p = s_.p;
    std::vector<float> scores = st.logits;
    if (int(st.generated.size()) < st.min_len) scores[p.speech_vocab_size] = -std::numeric_limits<float>::infinity();

    if (greedy_) return int32_t(std::max_element(scores.begin(), scores.end()) - scores.begin());

    const std::vector<double> prob = softmax(scores);
    std::vector<size_t> order(prob.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return prob[a] > prob[b]; });
    std::vector<double> top;
    double cum = 0.0;
    for (size_t i = 0; i < order.size() && cum < p.top_p && top.size() < p.top_k; ++i) {
        cum += prob[order[i]];
        top.push_back(prob[order[i]]);
    }
    int32_t token = int32_t(order[draw(top, st.rng)]);

    const size_t from = st.generated.size() > p.win_size ? st.generated.size() - p.win_size : 0;
    const auto rep = std::count(st.generated.begin() + std::ptrdiff_t(from), st.generated.end(), token);
    if (double(rep) >= double(p.win_size) * p.tau_r) {
        scores[size_t(token)] = -std::numeric_limits<float>::infinity();
        token = int32_t(draw(softmax(scores), st.rng));
    }
    return token;
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
