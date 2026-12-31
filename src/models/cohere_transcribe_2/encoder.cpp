// SPDX-FileCopyrightText: Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat: several utterances per graph, padded to the longest and masked, and
// the batch norm folded into the depthwise convolution.
//
// Convolutional subsampling (8x in time), a macaron conformer with rotary positions and
// normalized queries and keys, and the projector to the decoder's width. The graph starts with
// the features and leaves its frames on the device, for the decoder.
//
// Activations are [channels, frames, batch]; the 2D convolutions see (mel bin, frame,
// channel, batch).

#include "models/cohere_transcribe_2/cohere_transcribe_2.hpp"

#include <vwedjat/metrics.hpp>

#include "core/cpu.hpp"

#include <ggml-alloc.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace vwedjat::cohere_transcribe_2 {

namespace {

constexpr size_t kMaxNodes     = 16384; // of a graph
constexpr float  kBatchNormEps = 1e-5f; // torch.nn.BatchNorm1d's default, not in config.json

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
}

} // namespace

void GraphInputs::add(ggml_tensor * t, std::vector<int32_t> data) {
    ggml_set_input(t);
    tensors_.push_back(t);
    floats_.emplace_back();
    ints_.push_back(std::move(data));
}

ggml_tensor * GraphInputs::add(ggml_context * ctx, const std::vector<int64_t> & shape, std::vector<int32_t> data) {
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_I32, int(shape.size()), shape.data());
    add(t, std::move(data));
    return t;
}

ggml_tensor * GraphInputs::add(ggml_context * ctx, const std::vector<int64_t> & shape, std::vector<float> data) {
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, int(shape.size()), shape.data());
    ggml_set_input(t);
    tensors_.push_back(t);
    floats_.push_back(std::move(data));
    ints_.emplace_back();
    return t;
}

void GraphInputs::upload() const {
    for (size_t i = 0; i < tensors_.size(); ++i) {
        const void * data  = floats_[i].empty() ? static_cast<const void *>(ints_[i].data()) : floats_[i].data();
        const size_t bytes = (floats_[i].size() + ints_[i].size()) * 4;
        if (bytes != ggml_nbytes(tensors_[i])) {
            throw std::logic_error("cohere-transcribe-2: " + std::to_string(bytes) + " bytes for an input of " + std::to_string(ggml_nbytes(tensors_[i])));
        }
        ggml_backend_tensor_set(tensors_[i], data, 0, bytes);
    }
}

ggml_tensor * LayerRows::get(ggml_tensor * t, uint32_t layer) {
    views_.push_back(ggml_view_1d(ctx_, t, t->ne[0], size_t(layer) * t->nb[1]));
    return views_.back();
}

void LayerRows::expand(ggml_cgraph * gf, const std::vector<ggml_tensor *> & outputs) const {
    for (ggml_tensor * t : views_) ggml_build_forward_expand(gf, t);
    for (ggml_tensor * t : outputs) ggml_build_forward_expand(gf, t);
}

EncoderWeights EncoderWeights::declare(ModelLoader & ml, const Params & p) {
    EncoderWeights w;
    const int64_t d = p.enc_embd, C = p.sub_channels, K = p.conv_kernel, L = p.enc_layers;
    const auto to_f32 = [&](const std::string & name, const std::vector<int64_t> & shape) {
        return ml.computed(name + ".f32", shape, ml.read_host(name, shape));
    };
    const auto layer = [](int64_t l) { return "encoder.layers." + std::to_string(l) + "."; };
    const auto stacked = [&](const std::string & name, int64_t n) {
        std::vector<float> all;
        for (int64_t l = 0; l < L; ++l) {
            const std::vector<float> one = ml.read_host(layer(l) + name, {n});
            all.insert(all.end(), one.begin(), one.end());
        }
        return ml.computed("encoder.layers." + name, {n, L}, std::move(all));
    };

    const char * const ids[5] = {"0", "2", "3", "5", "6"}; // the convolutions of an nn.Sequential
    for (int i = 0; i < 5; ++i) {
        const std::string n = std::string("encoder.pre_encode.conv.") + ids[i];
        const bool pointwise = i == 2 || i == 4;
        w.sub_w[i] = to_f32(n + ".weight", pointwise ? std::vector<int64_t>{1, 1, C, C} : std::vector<int64_t>{3, 3, 1, C});
        w.sub_b[i] = to_f32(n + ".bias", {C});
    }
    w.sub_out_w = ml.require("encoder.pre_encode.out.weight", {C * (p.n_mels / 8), d});
    w.sub_out_b = to_f32("encoder.pre_encode.out.bias", {d});

    std::vector<float> dw_w, dw_b;
    for (int64_t l = 0; l < L; ++l) {
        const std::string n = layer(l);
        EncoderLayerWeights Lw;
        for (int f = 0; f < 2; ++f) {
            const std::string ff = n + "feed_forward" + std::to_string(f + 1) + ".";
            Lw.ff[f].gate = ml.require(ff + "gate_proj.weight", {d, p.enc_ff});
            Lw.ff[f].up   = ml.require(ff + "up_proj.weight", {d, p.enc_ff});
            Lw.ff[f].down = ml.require(ff + "down_proj.weight", {p.enc_ff, d});
        }
        Lw.o   = ml.require(n + "self_attn.linear_out.weight", {d, d});
        Lw.pw1 = ml.require(n + "conv.pointwise_conv1.weight", {d, 2 * d});
        Lw.pw2 = ml.require(n + "conv.pointwise_conv2.weight", {d, d});
        w.layers.push_back(Lw);

        // y = (conv(x) - mean) / sqrt(var + eps) * weight + bias, as one convolution
        std::vector<float> cw = ml.read_host(n + "conv.depthwise_conv.weight", {K, 1, d});
        std::vector<float> cb = ml.read_host(n + "conv.depthwise_conv.bias", {d});
        const std::vector<float> weight = ml.read_host(n + "conv.batch_norm.weight", {d});
        const std::vector<float> bias   = ml.read_host(n + "conv.batch_norm.bias", {d});
        const bool               folded = ml.format() == Format::GGUF; // the statistics are in the weight and the bias already
        std::vector<float> mean(size_t(d), 0.0f), var(size_t(d), 1.0f);
        if (!folded) {
            mean = ml.read_host(n + "conv.batch_norm.running_mean", {d});
            var  = ml.read_host(n + "conv.batch_norm.running_var", {d});
            ml.ignore_prefix(n + "conv.batch_norm.num_batches_tracked");
        }
        for (int64_t c = 0; c < d; ++c) {
            const size_t i = size_t(c);
            const float scale = folded ? weight[i] : weight[i] / std::sqrt(var[i] + kBatchNormEps);
            for (int64_t k = 0; k < K; ++k) cw[size_t(c * K + k)] *= scale;
            cb[i] = (cb[i] - mean[i]) * scale + bias[i];
        }
        dw_w.insert(dw_w.end(), cw.begin(), cw.end());
        dw_b.insert(dw_b.end(), cb.begin(), cb.end());
    }
    w.dw_w = ml.computed("encoder.layers.conv.depthwise.weight", {K * d, L}, std::move(dw_w));
    w.dw_b = ml.computed("encoder.layers.conv.depthwise.bias", {d, L}, std::move(dw_b));
    for (int f = 0; f < 2; ++f) {
        const std::string ff = "feed_forward" + std::to_string(f + 1);
        w.ff_norm[f] = stacked("norm_" + ff + ".weight", d);
        w.gate_b[f]  = stacked(ff + ".gate_proj.bias", p.enc_ff);
        w.up_b[f]    = stacked(ff + ".up_proj.bias", p.enc_ff);
        w.down_b[f]  = stacked(ff + ".down_proj.bias", d);
    }
    w.att_norm  = stacked("norm_self_att.weight", d);
    w.q_norm    = stacked("self_attn.q_norm.weight", d / p.enc_heads);
    w.k_norm    = stacked("self_attn.k_norm.weight", d / p.enc_heads);
    w.o_b       = stacked("self_attn.linear_out.bias", d);
    w.conv_norm = stacked("norm_conv.weight", d);
    w.pw1_b     = stacked("conv.pointwise_conv1.bias", 2 * d);
    w.pw2_b     = stacked("conv.pointwise_conv2.bias", d);
    w.out_norm  = to_f32("encoder.final_norm.weight", {d});
    w.bridge    = ml.require("transf_decoder._decoder.encoder_bridge.weight", {d, p.dec_embd});
    w.fbank     = FbankWeights::declare(ml, p);
    return w;
}

QkvWeights::QkvWeights(ModelLoader & ml, const Params & p, ggml_backend_dev_t device) {
    const int64_t d = p.enc_embd;
    std::vector<std::string> names, in_file; // find_tensor() takes the name in the file
    for (uint32_t l = 0; l < p.enc_layers; ++l) {
        names.push_back("encoder.layers." + std::to_string(l) + ".self_attn.linear_");
        in_file.push_back(ml.format() == Format::GGUF ? "a.blk." + std::to_string(l) + ".attn_" : names.back());
    }
    ctx_.reset(ggml_init({ggml_tensor_overhead() * names.size(), nullptr, /*no_alloc =*/ true}));
    if (!ctx_) throw std::runtime_error("cohere-transcribe-2: cannot create a ggml context for the attention weights");
    for (const std::string & n : in_file) {
        const TensorInfo * q = ml.find_tensor(n + "q.weight");
        if (!q) throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": tensor '" + n + "q.weight' is missing");
        if (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16 && q->type != GGML_TYPE_BF16 && q->type != GGML_TYPE_Q8_0) {
            throw std::runtime_error("cohere-transcribe-2: " + ml.path() + ": tensor '" + q->name + "' is " + q->dtype + ", expected F32, F16, BF16 or Q8_0");
        }
        layers_.push_back(ggml_new_tensor_2d(ctx_.get(), q->type, d, 3 * d));
    }
    buf_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), ggml_backend_dev_buffer_type(device)));
    if (!buf_) throw std::runtime_error(std::string("cohere-transcribe-2: cannot allocate the attention weights on ") + ggml_backend_dev_name(device));
    ggml_backend_buffer_set_usage(buf_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (size_t l = 0; l < names.size(); ++l) {
        ggml_tensor * t = layers_[l];
        size_t at = 0;
        for (const char * part : {"q.weight", "k.weight", "v.weight"}) {
            ml.read_host(names[l] + part, {d, d}); // checks it, and counts it as used
            const TensorInfo & info = *ml.find_tensor(in_file[l] + part);
            std::vector<char> bytes(info.size);
            std::ifstream in(info.file, std::ios::binary);
            in.seekg(std::streamoff(info.offset));
            if (info.type != t->type || !in.read(bytes.data(), std::streamsize(bytes.size()))) {
                throw std::runtime_error("cohere-transcribe-2: " + info.file + ": tensor '" + info.name + "' is " + info.dtype + ", the others of its layer " +
                                         ggml_type_name(t->type) + ", or the file is truncated");
            }
            ggml_backend_tensor_set(t, bytes.data(), at, bytes.size());
            at += bytes.size();
        }
    }
}

int stage_threads(ggml_backend_dev_t device) {
    const int cpus = effective_cpu_count();
    return ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU ? std::max(1, cpus / 2) : cpus;
}

//
// lanes
//

// A graph with a stream and memory of its own. ggml's scheduler waits for the device before it
// lays out a graph of another shape, and the encoder's change with every part: the next one is
// laid out and submitted on the other lane meanwhile, behind this one's event.
class Encoder::Lane {
public:
    explicit Lane(ggml_backend_dev_t device) : buft_(ggml_backend_dev_buffer_type(device)) {
        backends_.push_back(ggml_backend_dev_init(device, nullptr));
        if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) backends_.push_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        for (ggml_backend_t b : backends_) {
            if (!b) throw std::runtime_error(std::string("cohere-transcribe-2: cannot initialize a backend for ") + ggml_backend_dev_name(device));
            const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(b)), "ggml_backend_set_n_threads"));
            if (set_threads) set_threads(b, stage_threads(device));
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(device, &props);
        if (props.caps.events && props.caps.async) event_ = ggml_backend_event_new(device);
        sched_ = ggml_backend_sched_new(backends_.data(), nullptr, int(backends_.size()), kMaxNodes, /*parallel =*/ false, /*op_offload =*/ true);
    }
    ~Lane() {
        for (ggml_backend_t b : backends_) ggml_backend_synchronize(b);
        if (sched_) ggml_backend_sched_free(sched_);
        if (event_) ggml_backend_event_free(event_);
        for (ggml_backend_t b : backends_) ggml_backend_free(b);
    }
    Lane(const Lane &) = delete;
    Lane & operator=(const Lane &) = delete;

    ggml_backend_event_t event() const { return event_; } // null: the device has none

    // Waits for the lane's last graph, whose memory this one takes.
    ggml_context * begin(size_t max_nodes) {
        ggml_backend_synchronize(backends_[0]);
        ctx_.reset();
        max_nodes_ = max_nodes;
        meta_.resize(ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false));
        ctx_.reset(ggml_init({meta_.size(), meta_.data(), /*no_alloc =*/ true}));
        ggml_backend_sched_reset(sched_);
        return ctx_.get();
    }

    void synchronize() { ggml_backend_sched_synchronize(sched_); }

    // Lays the graph out, fills its inputs and submits it, after `before` when there is one.
    void submit(const LayerRows & rows, const std::vector<ggml_tensor *> & outputs, const GraphInputs & inputs, const Lane * before) {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_.get(), max_nodes_, false);
        rows.expand(gf, outputs);
        place(inputs);
        if (!ggml_backend_sched_alloc_graph(sched_, gf)) throw std::runtime_error("cohere-transcribe-2: cannot allocate an encoder graph");
        inputs.upload();
        if (before) ggml_backend_event_wait(backends_[0], before->event_);
        if (ggml_backend_sched_graph_compute_async(sched_, gf) != GGML_STATUS_SUCCESS) throw std::runtime_error("cohere-transcribe-2: the encoder failed");
        if (event_) ggml_backend_event_record(event_, backends_[0]);
    }

private:
    // The inputs in memory of the lane, on the device: the scheduler would put them on the
    // CPU, and wait for the stream to copy them.
    void place(const GraphInputs & inputs) {
        const size_t align = ggml_backend_buft_get_alignment(buft_);
        size_t size = align;
        for (const ggml_tensor * t : inputs.tensors()) size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft_, t), align);
        if (!inputs_ || ggml_backend_buffer_get_size(inputs_.get()) < size) {
            inputs_.reset();
            inputs_.reset(ggml_backend_buft_alloc_buffer(buft_, size));
            if (!inputs_) throw std::runtime_error("cohere-transcribe-2: cannot allocate the encoder's inputs");
        }
        ggml_tallocr alloc = ggml_tallocr_new(inputs_.get());
        for (ggml_tensor * t : inputs.tensors()) {
            if (ggml_tallocr_alloc(&alloc, t) != GGML_STATUS_SUCCESS) throw std::runtime_error("cohere-transcribe-2: cannot place an encoder input");
        }
    }

    ggml_backend_buffer_type_t  buft_;
    std::vector<ggml_backend_t> backends_; // the device first, then the CPU unless it is the device
    ggml_backend_event_t        event_ = nullptr;
    ggml_backend_sched_t        sched_ = nullptr;
    std::vector<uint8_t>        meta_;
    size_t                      max_nodes_ = 0;
    GgmlContext                 ctx_;
    GgmlBuffer                  inputs_;
};

EncodedFrames::EncodedFrames(const Params & p, ggml_backend_dev_t device, int max_slots) : capacity_(p.max_encoder_frames()), spare_(max_slots) {
    ctx_.reset(ggml_init({ggml_tensor_overhead(), nullptr, /*no_alloc =*/ true}));
    if (ctx_) {
        table_ = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, p.dec_embd, capacity_ * (max_slots + 1));
        buf_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), ggml_backend_dev_buffer_type(device)));
    }
    if (!buf_) throw std::runtime_error(std::string("cohere-transcribe-2: cannot allocate the encoder's output on ") + ggml_backend_dev_name(device));
}

std::vector<float> EncodedFrames::get(int slot, int64_t n_frames) const {
    std::vector<float> out(size_t(n_frames * table_->ne[0]));
    ggml_backend_tensor_get(table_, out.data(), size_t(slot * capacity_) * table_->nb[1], out.size() * sizeof(float));
    return out;
}

void EncodedFrames::set(int slot, const std::vector<float> & frames) const {
    ggml_backend_tensor_set(table_, frames.data(), size_t(slot * capacity_) * table_->nb[1], frames.size() * sizeof(float));
}

Encoder::Encoder(const Shared & s) : s_(s) {
    lanes_.push_back(std::make_unique<Lane>(s.device));
    if (lanes_[0]->event()) lanes_.push_back(std::make_unique<Lane>(s.device));
    event_done_ = reinterpret_cast<bool (*)(ggml_backend_event_t)>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(s.device), "ggml_backend_event_done"));
}

Encoder::~Encoder() = default;

void Encoder::finished(int64_t part) {
    std::lock_guard<std::mutex> lock(mu_);
    finished_ = std::max(finished_, part);
}

bool Encoder::done(int64_t part) {
    std::lock_guard<std::mutex> lock(mu_);
    if (part <= finished_) return true;
    // the lane still has this part: a later one there would have waited for it
    if (!event_done_ || !event_done_(lane(part).event())) return false;
    finished_ = part;
    return true;
}

void Encoder::wait(int64_t part) {
    if (done(part)) return;
    ggml_backend_event_synchronize(lane(part).event());
    finished(part);
}

// Each output equals that of its utterance alone, because every op that mixes frames sees
// only the utterance's own: the subsampling runs on it alone, the convolutions of the layers read
// zeros past its end, the padding they have alone, and attention masks the keys past it.
int64_t Encoder::submit(const std::vector<const std::vector<float> *> & pcm, const std::vector<int> & slots, const EncodedFrames & to) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    if (pcm.empty() || slots.size() != pcm.size()) {
        throw std::logic_error("cohere-transcribe-2: " + std::to_string(pcm.size()) + " utterances and " + std::to_string(slots.size()) + " slots");
    }
    std::vector<int64_t> n; // mel frames of each
    for (const std::vector<float> * x : pcm) {
        n.push_back(p.mel_frames(int64_t(x->size())));
        if (n.back() < 2) throw std::logic_error("cohere-transcribe-2: an utterance of " + std::to_string(x->size()) + " samples has no features");
    }
    const int64_t B = int64_t(pcm.size()), d = p.enc_embd, H = p.enc_heads, dk = d / H, K = p.conv_kernel, C = p.sub_channels;

    int64_t P = 0; // the frames of all of them after the subsampling
    for (const int64_t f : n) P += Params::encoder_frames(f);
    // room for every tensor of the graph: ggml aborts past the limit
    const size_t max_nodes = 384 + 32 * size_t(B) + 128 * size_t(p.enc_layers);
    if (max_nodes > kMaxNodes) {
        throw std::runtime_error("cohere-transcribe-2: " + std::to_string(B) + " utterances are too many for one batch of the encoder");
    }
    const int64_t number = parts_ + 1;
    Lane & on = lane(number);
    ggml_context * ctx = on.begin(max_nodes);
    finished(number - int64_t(lanes_.size())); // what this lane ran before
    GraphInputs in;
    LayerRows   layer_rows(ctx);
    std::vector<std::pair<std::string, ggml_tensor *>> traced;
    const auto tap = [&](const std::string & name, ggml_tensor * t) {
        if (!trace) return;
        ggml_set_output(t);
        traced.emplace_back(name, t);
    };
    const auto channel_bias = [&](ggml_tensor * x, ggml_tensor * b) { return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, C)); };

    // Subsampling, an utterance at a time: alone it has no padding to keep out of the
    // convolutions, and its activations, 32 times as large as those of the layers, stay in the
    // last-level cache of a GPU.
    std::vector<int64_t>       len;   // encoder frames of each
    std::vector<ggml_tensor *> parts; // [d, len]
    ggml_tensor * mel = log_mel(ctx, p, w.fbank, in, pcm, n); // [n_mels, frames of the longest, B]
    tap("features", mel);
    for (int64_t b = 0; b < B; ++b) {
        const int64_t f = n[size_t(b)];
        ggml_tensor * x = ggml_view_4d(ctx, mel, p.n_mels, f, 1, 1, mel->nb[1], mel->nb[2], mel->nb[2], size_t(b) * mel->nb[2]);
        x = ggml_silu(ctx, channel_bias(ggml_conv_2d_direct(ctx, w.sub_w[0], x, 2, 2, 1, 1, 1, 1), w.sub_b[0]));
        for (int i = 1; i <= 2; ++i) {
            const int dw = 2 * i - 1, pw = 2 * i;
            x = channel_bias(ggml_conv_2d_dw_direct(ctx, w.sub_w[dw], x, 2, 2, 1, 1, 1, 1), w.sub_b[dw]);
            x = ggml_silu(ctx, channel_bias(ggml_conv_2d_direct(ctx, w.sub_w[pw], x, 1, 1, 0, 0, 1, 1), w.sub_b[pw]));
        }
        len.push_back(x->ne[1]);
        if (len.back() != Params::encoder_frames(f)) {
            throw std::logic_error("cohere-transcribe-2: subsampling gave " + std::to_string(len.back()) + " frames, expected " +
                                   std::to_string(Params::encoder_frames(f)));
        }
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3)); // [bins, C, len]: the bin innermost
        parts.push_back(linear(ctx, ggml_reshape_2d(ctx, x, x->ne[0] * C, len.back()), w.sub_out_w, w.sub_out_b));
    }
    while (parts.size() > 1) { // neighbours first: each frame is copied log2(B) times
        std::vector<ggml_tensor *> joined;
        for (size_t i = 0; i < parts.size(); i += 2) joined.push_back(i + 1 < parts.size() ? ggml_concat(ctx, parts[i], parts[i + 1], 1) : parts[i]);
        parts = std::move(joined);
    }

    // The layers keep the frames of all utterances one after the other, x [d, P]: one large
    // product with the weights, without padding. Attention and the convolution see an utterance
    // at a time, [.., T, B]: `padded` takes the frames there and `packed` back.
    ggml_tensor * x = parts.front();
    tap("subsampled", x);
    const int64_t T = *std::max_element(len.begin(), len.end()), TB = T * B;
    const bool equal = P == TB;
    std::vector<int32_t> positions(static_cast<size_t>(T));
    std::iota(positions.begin(), positions.end(), 0);
    ggml_tensor * pos = in.add(ctx, {T}, std::move(positions));
    ggml_tensor * to_padded = nullptr, * to_packed = nullptr; // the frame that each one is, any for padding
    ggml_tensor * frames = nullptr, * keys = nullptr;         // [1, T * B] 1 or 0; [T, T, 1, B] 0 or -inf
    std::vector<int32_t> padded_ids(equal ? 0 : size_t(TB), 0), packed_ids;
    if (!equal) {
        std::vector<float> f(size_t(TB), 0.0f), k(size_t(TB), -INFINITY);
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t t = 0; t < len[size_t(b)]; ++t) {
                const size_t i = size_t(b * T + t);
                padded_ids[i] = int32_t(packed_ids.size());
                packed_ids.push_back(int32_t(i));
                f[i] = 1.0f;
                k[i] = 0.0f;
            }
        }
        to_padded = in.add(ctx, {TB}, std::move(padded_ids));
        to_packed = in.add(ctx, {P}, std::move(packed_ids));
        frames    = in.add(ctx, {1, TB}, std::move(f));
        keys      = ggml_repeat_4d(ctx, in.add(ctx, {T, 1, 1, B}, std::move(k)), T, T, 1, B);
        if (s_.flash_encoder) keys = ggml_cast(ctx, keys, GGML_TYPE_F16); // the type of its masks
    }
    const auto padded = [&](ggml_tensor * t) { return equal ? t : ggml_get_rows(ctx, t, to_padded); };
    const auto packed = [&](ggml_tensor * t) { return equal ? t : ggml_get_rows(ctx, t, to_packed); };

    for (uint32_t l = 0; l < p.enc_layers; ++l) {
        const EncoderLayerWeights & Lw = w.layers[l];
        const auto row = [&](ggml_tensor * t) { return layer_rows.get(t, l); };
        const auto feed_forward = [&](int f) { // half a step
            ggml_tensor * norm = row(w.ff_norm[f]), * gate_b = row(w.gate_b[f]), * up_b = row(w.up_b[f]), * down_b = row(w.down_b[f]);
            ggml_tensor * h = rms_norm(ctx, x, norm, p.enc_eps);
            // up before the activation: the activation and its product are then neighbours (LayerRows)
            h = ggml_mul(ctx, linear(ctx, h, Lw.ff[f].up, up_b), ggml_silu(ctx, linear(ctx, h, Lw.ff[f].gate, gate_b)));
            return ggml_add(ctx, x, ggml_scale(ctx, linear(ctx, h, Lw.ff[f].down, down_b), 0.5f));
        };
        x = feed_forward(0);

        { // self-attention; queries and keys are normalized before the rotation
            ggml_tensor * h = padded(rms_norm(ctx, x, row(w.att_norm), p.enc_eps));
            ggml_tensor * qkv = ggml_mul_mat(ctx, s_.qkv->layer(l), h); // [3 d, T * B]
            const auto heads = [&](int64_t i) { // [dk, H, T, B]
                return ggml_view_4d(ctx, qkv, dk, H, T, B, size_t(dk) * qkv->nb[0], qkv->nb[1], size_t(T) * qkv->nb[1], size_t(i * d) * qkv->nb[0]);
            };
            const auto rotate = [&](ggml_tensor * t, ggml_tensor * norm) {
                t = ggml_rope_ext(ctx, rms_norm(ctx, t, row(norm), p.enc_eps), pos, nullptr, int(dk), GGML_ROPE_TYPE_NEOX, 0,
                                  p.enc_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                return ggml_permute(ctx, t, 0, 2, 1, 3); // [dk, T, H, B]
            };
            ggml_tensor * q = rotate(heads(0), w.q_norm), * k = rotate(heads(1), w.k_norm);
            const float scale = 1.0f / std::sqrt(float(dk));
            if (s_.flash_encoder) {
                h = ggml_flash_attn_ext(ctx, q, k, ggml_permute(ctx, heads(2), 0, 2, 1, 3), keys, scale, 0.0f, 0.0f); // [dk, H, T, B]
            } else {
                ggml_tensor * v    = ggml_cont(ctx, ggml_permute(ctx, heads(2), 1, 2, 0, 3)); // [T, dk, H, B]
                ggml_tensor * attn = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), keys, scale, 0.0f);
                h = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, attn), 0, 2, 1, 3));
            }
            x = ggml_add(ctx, x, linear(ctx, packed(ggml_reshape_2d(ctx, h, d, TB)), Lw.o, row(w.o_b)));
        }

        { // convolution module
            ggml_tensor * h = linear(ctx, rms_norm(ctx, x, row(w.conv_norm), p.enc_eps), Lw.pw1, row(w.pw1_b)); // [2d, P]
            const auto half = [&](int64_t i) { return ggml_view_2d(ctx, h, d, P, h->nb[1], size_t(i * d) * h->nb[0]); };
            h = padded(ggml_mul(ctx, half(0), ggml_sigmoid(ctx, half(1))));
            if (frames) h = ggml_mul(ctx, h, frames);
            // as a 2D depthwise convolution of height 1: [T, 1, d, B]
            h = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, h, d, T, B), 1, 0, 2, 3)), T, 1, d, B);
            ggml_tensor * kernel = ggml_reshape_4d(ctx, row(w.dw_w), K, 1, 1, d);
            h = ggml_conv_2d_dw_direct(ctx, kernel, h, 1, 1, int(K / 2), 0, 1, 1);
            h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, h, T, d, B), 1, 0, 2, 3)); // [d, T, B]
            h = ggml_silu(ctx, ggml_add(ctx, packed(ggml_reshape_2d(ctx, h, d, TB)), row(w.dw_b)));
            x = ggml_add(ctx, x, linear(ctx, h, Lw.pw2, row(w.pw2_b)));
        }

        x = feed_forward(1);
        tap("layer." + std::to_string(l), x);
    }
    x = ggml_mul_mat(ctx, w.bridge, rms_norm(ctx, x, w.out_norm, p.enc_eps)); // [dec_embd, P]
    tap("projected", x);

    std::vector<int32_t> rows;
    for (int64_t b = 0; b < B; ++b) {
        if (len[size_t(b)] > to.capacity()) {
            throw std::logic_error("cohere-transcribe-2: " + std::to_string(len[size_t(b)]) + " encoder frames, a slot holds " + std::to_string(to.capacity()));
        }
        for (int64_t t = 0; t < len[size_t(b)]; ++t) rows.push_back(int32_t(slots[size_t(b)] * to.capacity() + t));
    }
    ggml_tensor * stored = ggml_set_rows(ctx, to.table(), x, in.add(ctx, {P}, std::move(rows)));

    on.submit(layer_rows, {stored}, in, lanes_.size() > 1 && number > 1 ? &lane(number - 1) : nullptr);
    parts_ = number;
    if (!on.event() || trace) {
        on.synchronize();
        finished(number);
    }
    for (const auto & [name, t] : traced) {
        std::vector<float> & o = (*trace)[name];
        o.resize(size_t(ggml_nelements(t)));
        ggml_backend_tensor_get(t, o.data(), 0, ggml_nbytes(t));
    }
    return number;
}

} // namespace vwedjat::cohere_transcribe_2
