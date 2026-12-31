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

CosyVoice3LlmKVCachePool::CosyVoice3LlmKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots, int64_t capacity)
    : KVCachePool("cosyvoice-3-tts-streaming llm", device, max_slots, /*padding_slots =*/ 0, [&] {
          KVGroupConfig c;
          c.name     = "self-attention";
          c.history  = KVHistory::Append;
          c.n_layers = p.n_layer;
          c.n_heads  = p.n_head_kv;
          c.head_dim = p.head_dim();
          c.capacity = capacity;
          c.type     = GGML_TYPE_F16;
          c.v_layout = KVLayout::PositionFirst;
          return std::vector<KVGroupConfig>{c};
      }()) {}

Llm::Llm(const Shared & s, GraphRunner & gr, int max_slots)
    : s_(s), gr_(gr), slots_(size_t(max_slots)), kv_(s.p, s.device, max_slots, kMaxContext) {}

void Llm::reset_slot(int slot) {
    kv_.reset(slot);
    Slot & st = slots_.at(size_t(slot));
    const auto rng = st.rng;
    st = Slot{};
    st.rng = rng;
}

std::vector<int32_t> Llm::forward(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) {
    const Params & p = s_.p;
    const int n_items = int(batch.items.size());
    std::vector<int32_t> out(size_t(n_items), -1);

    // decode rows first, so that they form one batch of the cache's reads and writes
    std::vector<Row> decode, prefill;
    const size_t n = static_cast<size_t>(n_items);
    std::vector<int>  last_decode(n, -1), last_prefill(n, -1), item_slot(n, 0);
    std::vector<bool> sample_now(n, false);

    for (int i = 0; i < n_items; ++i) {
        const BatchItem & item = batch.items[size_t(i)];
        Slot & st = slots_.at(size_t(item.slot));
        const int n_kv = int(kv_.length(CosyVoice3LlmKVCachePool::kSelf, item.slot));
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
            const int n_new = int(units.size() - first);
            if (n_kv + n_new > kMaxContext) {
                throw std::runtime_error("cosyvoice-3-tts-streaming: LLM prompt of " + std::to_string(n_kv + n_new) +
                                         " tokens, the context holds " + std::to_string(kMaxContext));
            }
            for (size_t u = first; u < units.size(); ++u) {
                const int32_t id = units[u];
                if (id < 0 || uint32_t(id) >= p.n_text_vocab + p.n_speech_embd) {
                    throw std::runtime_error("cosyvoice-3-tts-streaming: LLM input id " + std::to_string(id) +
                                             ", expected < " + std::to_string(p.n_text_vocab + p.n_speech_embd));
                }
                prefill.push_back({i, item.slot, id, n_kv + int(u - first)});
            }
            if (n_new > 0) last_prefill[size_t(i)] = int(prefill.size()) - 1;
        } else {
            if (st.logits.empty()) {
                throw std::logic_error("cosyvoice-3-tts-streaming: decode step for slot " + std::to_string(item.slot) +
                                       " before its prompt");
            }
            sample_now[size_t(i)] = true;
            if (st.pending >= 0) {
                if (n_kv + 1 > kMaxContext) {
                    out[size_t(i)] = kEnd; // context full: the request ends here
                    sample_now[size_t(i)] = false;
                    continue;
                }
                decode.push_back({i, item.slot, LlmInput::speech(p, st.pending), n_kv});
                last_decode[size_t(i)] = int(decode.size()) - 1;
            }
        }
    }

    const int n_decode = int(decode.size());
    std::vector<int> last_row(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (last_decode[i] >= 0) last_row[i] = last_decode[i];
        if (last_prefill[i] >= 0) last_row[i] = n_decode + last_prefill[i];
    }
    std::vector<Row> rows = std::move(decode);
    rows.insert(rows.end(), prefill.begin(), prefill.end());
    if (!rows.empty()) run(rows, n_decode, last_row);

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
// together. The decode items attend in one batch over the cache, read up to the longest
// of them and masked per item; each prefill item attends on its own. Every item writes its
// new K / V before it reads, and the logits of its last row go to its slot.
// TODO: graphs kept per batch shape (GraphRunner keys) so that CUDA replays them; the graph
// is rebuilt at every step now.
void Llm::run(const std::vector<Row> & rows, int n_decode, const std::vector<int> & last_row_of_item) {
    metrics::Span span("llm");
    constexpr int kSelf = CosyVoice3LlmKVCachePool::kSelf;
    // the decode read's length is part of the graph's shape: a few sizes, not one per step
    constexpr int64_t kReadStep = 64;
    const Params &     p  = s_.p;
    const LlmWeights & w  = s_.llm;
    const int64_t      T  = int64_t(rows.size());
    const int64_t      d  = p.n_embd, hd = p.head_dim(), nh = p.n_head, nkv = p.n_head_kv;
    const int64_t      V  = p.n_speech_embd;
    const int64_t      D  = n_decode;

    // items with rows, decode ones first: [first row, n rows)
    struct Seg { int item, slot, first, n, n_past; };
    std::vector<Seg> segs;
    for (int r = 0; r < int(T); ++r) {
        if (r < n_decode || segs.empty() || segs.back().item != rows[size_t(r)].item) {
            segs.push_back({rows[size_t(r)].item, rows[size_t(r)].slot, r, 0, rows[size_t(r)].pos});
        }
        segs.back().n++;
    }
    std::vector<int> decode_slots;
    int64_t n_read = 0;
    for (int j = 0; j < n_decode; ++j) {
        decode_slots.push_back(segs[size_t(j)].slot);
        n_read = std::max(n_read, int64_t(segs[size_t(j)].n_past) + 1);
    }
    n_read = std::min((n_read + kReadStep - 1) / kReadStep * kReadStep, kv_.capacity(kSelf));

    // graph nodes: per layer ~20 for all rows plus ~16 per item
    const size_t max_nodes = 256 + size_t(p.n_layer) * (32 + 24 * segs.size());
    ggml_context * ctx = gr_.begin(0, max_nodes);

    ggml_tensor * text_ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * speech_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * is_speech  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
    ggml_tensor * pos        = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_tensor * out_rows   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, int64_t(segs.size()));
    for (ggml_tensor * t : {text_ids, speech_ids, is_speech, pos, out_rows}) ggml_set_input(t);

    // the decode batch: a row per item, masked past its own length
    KVReadRows  decode_read{};
    KVWriteRows decode_write{};
    ggml_tensor * decode_mask = nullptr;
    if (D > 0) {
        decode_read  = kv_.read_rows(ctx, kSelf, D, n_read);
        decode_write = kv_.write_rows(ctx, kSelf, D, 1);
        decode_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_read, 1, 1, D);
        ggml_set_input(decode_mask);
    }
    // each prefill item: causal mask {n_past + n, n}, row i sees the cache up to n_past + i
    std::vector<KVReadRows>    prefill_read;
    std::vector<KVWriteRows>   prefill_write;
    std::vector<ggml_tensor *> prefill_mask;
    for (size_t j = size_t(n_decode); j < segs.size(); ++j) {
        const Seg & sg = segs[j];
        prefill_read.push_back(kv_.read_rows(ctx, kSelf, 1, sg.n_past + sg.n));
        prefill_write.push_back(kv_.write_rows(ctx, kSelf, 1, sg.n));
        prefill_mask.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sg.n_past + sg.n, sg.n));
        ggml_set_input(prefill_mask.back());
    }

    // the two tables give each row its embedding: is_speech picks one
    ggml_tensor * e_text   = ggml_get_rows(ctx, w.embed_text, text_ids);
    ggml_tensor * e_speech = ggml_get_rows(ctx, w.embed_speech, speech_ids);
    ggml_tensor * x = ggml_add(ctx, e_text, ggml_mul(ctx, ggml_sub(ctx, e_speech, e_text), is_speech));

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

        // rows [first, first + n) of a {hd, heads, T} projection, as the cache takes them
        const auto rows_of = [&](ggml_tensor * t, int64_t first, int64_t n) {
            return ggml_view_3d(ctx, t, hd, t->ne[1], n, t->nb[1], t->nb[2], size_t(first) * t->nb[2]);
        };
        // heads share a KV head in groups of nh / nkv: mul_mat broadcasts over dim 2
        const auto attend = [&](const KVPair & all, ggml_tensor * Q, ggml_tensor * mask, int64_t n_q, int64_t n_b) {
            ggml_tensor * kq = ggml_mul_mat(ctx, all.k, Q);                         // {n_ctx, n_q, nh, n_b}
            kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
            ggml_tensor * o = ggml_mul_mat(ctx, all.v, kq);                         // {hd, n_q, nh, n_b}
            return ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), d, n_q * n_b);
        };

        ggml_tensor * attn = nullptr;
        if (D > 0) {
            const KVPair now = kv_.write(ctx, decode_write, int(l), {rows_of(k, 0, D), rows_of(v, 0, D)});
            const KVPair all = kv_.read(ctx, decode_read, now);                     // K {hd, n_read, nkv, D}
            ggml_tensor * Q  = ggml_permute(ctx, ggml_reshape_4d(ctx, rows_of(q, 0, D), hd, nh, 1, D), 0, 2, 1, 3);
            attn = attend(all, Q, decode_mask, 1, D);
        }
        for (size_t j = size_t(n_decode); j < segs.size(); ++j) {
            const Seg &  sg  = segs[j];
            const size_t i   = j - size_t(n_decode);
            const KVPair now = kv_.write(ctx, prefill_write[i], int(l), {rows_of(k, sg.first, sg.n), rows_of(v, sg.first, sg.n)});
            const KVPair all = kv_.read(ctx, prefill_read[i], now);                // K {hd, n_ctx, nkv, 1}
            ggml_tensor * Q  = ggml_permute(ctx, rows_of(q, sg.first, sg.n), 0, 2, 1, 3); // {hd, n, nh}
            ggml_tensor * o  = attend(all, Q, prefill_mask[i], sg.n, 1);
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
    ggml_cgraph * gf = gr_.graph(logits);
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
    if (D > 0) {
        kv_.set_rows(decode_read, decode_slots);
        kv_.set_rows(decode_write, decode_slots);
        std::vector<float> m(size_t(n_read * D), 0.0f);
        for (int64_t j = 0; j < D; ++j) {
            for (int64_t c = segs[size_t(j)].n_past + 1; c < n_read; ++c) m[size_t(j * n_read + c)] = -INFINITY;
        }
        ggml_backend_tensor_set(decode_mask, m.data(), 0, ggml_nbytes(decode_mask));
    }
    for (size_t j = size_t(n_decode); j < segs.size(); ++j) {
        const Seg &   sg    = segs[j];
        const size_t  i     = j - size_t(n_decode);
        const int64_t n_ctx = sg.n_past + sg.n;
        kv_.set_rows(prefill_read[i], {sg.slot});
        kv_.set_rows(prefill_write[i], {sg.slot});
        std::vector<float> m(size_t(n_ctx * sg.n), 0.0f);
        for (int64_t r = 0; r < sg.n; ++r) {
            for (int64_t c = sg.n_past + r + 1; c < n_ctx; ++c) m[size_t(r * n_ctx + c)] = -INFINITY;
        }
        ggml_backend_tensor_set(prefill_mask[i], m.data(), 0, ggml_nbytes(prefill_mask[i]));
    }
    gr_.compute(gf);

    std::vector<float> all(size_t(V) * segs.size());
    ggml_backend_tensor_get(logits, all.data(), 0, ggml_nbytes(logits));
    for (size_t j = 0; j < segs.size(); ++j) {
        kv_.commit(kSelf, segs[j].slot, segs[j].n);
        Slot & st = slots_.at(size_t(segs[j].slot));
        st.logits.assign(all.begin() + std::ptrdiff_t(j * size_t(V)), all.begin() + std::ptrdiff_t((j + 1) * size_t(V)));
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
