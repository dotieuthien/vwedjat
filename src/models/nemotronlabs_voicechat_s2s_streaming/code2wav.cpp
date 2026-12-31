// The audio codec's decoder (the checkpoint's tts_model.audio_codec), the network of the
// `code2wav` stage: a frame's codes -> its latent (the sum of the codebooks' rows) -> three
// upsampling steps, each a transposed convolution that multiplies the time steps and blocks of
// a causal depthwise convolution, a norm and two pointwise layers -> per time step the
// magnitudes and phases of a short spectrum -> its inverse transform, windowed, overlapped and
// added into samples.
//
// The latent and everything after the last layer are computed on the host: a frame of codes
// is 441 spectra of 9 bins in the published model.

#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include "core/graph.hpp"

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::nemotronlabs_voicechat_s2s_streaming {

namespace {

std::string name_of(int slot) { return "slot " + std::to_string(slot); }

std::vector<float> floats(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32) {
        throw std::runtime_error(std::string(kName) + ": tensor " + t->name + " is " + ggml_type_name(t->type) + ", expected f32");
    }
    std::vector<float> v(size_t(ggml_nelements(t)));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

// W x in single precision on every device. The decoder ends in phases and log-magnitudes, and
// a product rounded to 10 bits of mantissa (CUDA's tensor cores, from 4 columns on) in the two
// wide stages puts the samples 3e-2 of the signal's peak away. Up to 3 columns are multiplied
// by a kernel that does not round, so the columns go 3 at a time, as a batch.
ggml_tensor * exact_product(ggml_context * ctx, ggml_tensor * W, ggml_tensor * x) {
    const int64_t n = x->ne[1], together = n % 3 == 0 ? 3 : n % 2 == 0 ? 2 : 1;
    return ggml_reshape_2d(ctx, ggml_mul_mat(ctx, W, ggml_reshape_3d(ctx, x, x->ne[0], together, n / together)), W->ne[1], n);
}

} // namespace

CodecWeights CodecWeights::declare(ModelLoader & ml, const Params & p) {
    const std::string codec = "tts_model.audio_codec.";
    CodecWeights w;

    for (uint32_t i = 0; i < p.n_codebooks; ++i) {
        const std::string n = std::to_string(i);
        w.codebooks.push_back({
            ml.require(codec + "prvq.mus_list." + n, {p.latent, p.codebook_size}),
            ml.require(codec + "prvq._variance_list." + n + ".variance", {1}),
        });
    }

    // The decoder mirrors the encoder: its stages run from the last multiplier and rate to
    // the first. The modules are numbered in a row: a stage's transposed conv, then its blocks.
    const int64_t expand = 4; // a block's hidden channels over its channels
    int64_t in = p.latent, layer = 0;
    for (int stage = 2; stage >= 0; --stage) {
        const int64_t c = int64_t(p.codec_hidden) * p.codec_mult[stage];
        const std::string layers = codec + "decoder.layers.";
        CodecStage S;
        S.up = ml.require(layers + std::to_string(layer++) + ".weight", {p.codec_rates[stage], c, in});
        for (uint32_t b = 0; b < p.codec_blocks; ++b) {
            const std::string pre = layers + std::to_string(layer++) + ".";
            CodecBlock B;
            B.dw_w   = ml.require(pre + "dwconv.weight", {p.codec_kernel, 1, c});
            B.dw_b   = ml.require(pre + "dwconv.bias", {c});
            B.norm_w = ml.require(pre + "norm.weight", {c});
            B.norm_b = ml.require(pre + "norm.bias", {c});
            B.pw1_w  = ml.require(pre + "pwconv1.weight", {c, expand * c});
            B.pw1_b  = ml.require(pre + "pwconv1.bias", {expand * c});
            B.pw2_w  = ml.require(pre + "pwconv2.weight", {expand * c, c});
            B.pw2_b  = ml.require(pre + "pwconv2.bias", {c});
            S.blocks.push_back(B);
        }
        w.stages.push_back(std::move(S));
        in = c;
    }
    w.out = ml.require(codec + "decoder.layers." + std::to_string(layer) + ".weight", {in, int64_t(p.codec_n_fft) + 2});

    // audio -> codes: only for cloning a voice from a recording, which the stored voices do not need
    ml.ignore_prefix(codec + "encoder.");
    return w;
}

VoiceChatCodec::VoiceChatCodec(const Params & p, const CodecWeights & w, const std::vector<int64_t> & silence_codes,
                               const std::vector<int64_t> & control_codes, GraphRunner & gr, int max_slots)
    : p_(p), w_(w), gr_(gr), max_slots_(max_slots), control_(control_codes) {
    const std::string name = kName;
    if (max_slots < 1) throw std::logic_error(name + ": a codec of " + std::to_string(max_slots) + " slots");
    bool blocks = w.stages.size() == 3;
    for (const CodecStage & S : w.stages) blocks = blocks && S.blocks.size() == p.codec_blocks;
    if (!blocks || w.codebooks.size() != p.n_codebooks || silence_codes.size() != p.n_codebooks) {
        throw std::logic_error(name + ": the codec has " + std::to_string(w.stages.size()) + " stages, " + std::to_string(w.codebooks.size()) +
                               " codebooks and " + std::to_string(silence_codes.size()) + " silence codes, expected 3 stages of " +
                               std::to_string(p.codec_blocks) + " blocks and " + std::to_string(p.n_codebooks) + " of the others");
    }
    const size_t N = p.codec_n_fft, hop = p.codec_hop;
    spec_frames_ = size_t(p.codec_rates[0]) * p.codec_rates[1] * p.codec_rates[2];
    // A frame of the spectrum gives hop samples only when what the frames overlap by splits evenly on its two sides.
    if (N < 2 || N % 2 != 0 || hop < 1 || hop > N || (N - hop) % 2 != 0 || spec_frames_ == 0 || p.codec_kernel < 1 || p.codec_hidden == 0 ||
        spec_frames_ * hop != p.codec_samples_per_token) {
        throw std::logic_error(name + ": a codec with n_fft " + std::to_string(N) + ", hop " + std::to_string(hop) + ", rates " +
                               std::to_string(p.codec_rates[0]) + " " + std::to_string(p.codec_rates[1]) + " " + std::to_string(p.codec_rates[2]) +
                               ", kernel " + std::to_string(p.codec_kernel) + " and " + std::to_string(p.codec_samples_per_token) +
                               " samples a frame of codes");
    }
    for (const int64_t code : silence_codes) {
        if (code < 0 || code >= int64_t(p.codebook_size)) {
            throw std::logic_error(name + ": silence code " + std::to_string(code) + " is no row of a codebook of " + std::to_string(p.codebook_size));
        }
    }
    for (const int64_t code : control_codes) {
        if (code >= 0 && code < int64_t(p.codebook_size)) {
            throw std::logic_error(name + ": control code " + std::to_string(code) + " is a row of a codebook of " + std::to_string(p.codebook_size));
        }
    }
    silence_.assign(silence_codes.begin(), silence_codes.end());

    // The samples of a call overlap frames before it: as many as reach into them from each side.
    const size_t pad = (N - hop) / 2, reach = (pad + hop - 1) / hop;
    keep_ = 2 * reach;
    const double pi = 3.14159265358979323846;
    window_.resize(N);
    for (size_t n = 0; n < N; ++n) window_[n] = float(0.5 - 0.5 * std::cos(2.0 * pi * double(n) / double(N))); // periodic Hann
    const size_t bins = N / 2 + 1;
    cos_.resize(N * bins);
    sin_.resize(N * bins);
    for (size_t n = 0; n < N; ++n) {
        for (size_t k = 0; k < bins; ++k) {
            const double angle = 2.0 * pi * double((k * n) % N) / double(N);
            cos_[n * bins + k] = std::cos(angle);
            sin_[n * bins + k] = std::sin(angle);
        }
    }
    {
        std::vector<float> squares((keep_ + spec_frames_ - 1) * hop + N, 0.0f);
        for (size_t f = 0; f < keep_ + spec_frames_; ++f) {
            for (size_t n = 0; n < N; ++n) squares[f * hop + n] += window_[n] * window_[n];
        }
        const size_t first = pad + reach * hop;
        envelope_.assign(squares.begin() + std::ptrdiff_t(first), squares.begin() + std::ptrdiff_t(first + spec_frames_ * hop));
        for (const float e : envelope_) {
            if (!(e > 1e-11f)) {
                throw std::logic_error(name + ": the codec's windows (n_fft " + std::to_string(N) + ", hop " + std::to_string(hop) +
                                       ") leave a sample uncovered");
            }
        }
    }
    tail_.assign(size_t(max_slots), std::vector<float>(keep_ * N, 0.0f));
    for (const CodecWeights::Codebook & book : w.codebooks) codebooks_.push_back(floats(book.mus));

    const int64_t K = p.codec_kernel;
    size_t n_blocks = 0;
    for (const CodecStage & S : w.stages) n_blocks += S.blocks.size();
    const ggml_init_params params = {ggml_tensor_overhead() * (w.stages.size() + n_blocks + 1), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    for (const CodecStage & S : w.stages) {
        up_.push_back(ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, S.up->ne[2], S.up->ne[0] * S.up->ne[1]));
        for (size_t b = 0; b < S.blocks.size(); ++b) {
            state_.push_back(K > 1 ? ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, S.up->ne[1] * (K - 1), max_slots) : nullptr);
        }
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr.device()));
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error(name + ": cannot allocate the codec's state of " + std::to_string(max_slots) + " conversations on " +
                                 ggml_backend_dev_name(gr.device()));
    }
    try {
        ggml_backend_buffer_clear(buf_, 0);
        // A stage's transposed conv, kernel = stride, is a matrix from a time step's channels
        // to those of the steps it becomes: stored [step][output][input], wanted [input][step, output].
        for (size_t s = 0; s < w.stages.size(); ++s) {
            const ggml_tensor *      W = w.stages[s].up;
            const size_t             steps_out = size_t(W->ne[0] * W->ne[1]), in = size_t(W->ne[2]);
            const std::vector<float> stored = floats(W);
            std::vector<float>       matrix(stored.size());
            for (size_t i = 0; i < in; ++i) {
                for (size_t r = 0; r < steps_out; ++r) matrix[i + in * r] = stored[r + steps_out * i];
            }
            ggml_backend_tensor_set(up_[s], matrix.data(), 0, ggml_nbytes(up_[s]));
        }
    } catch (...) {
        ggml_backend_buffer_free(buf_);
        ggml_free(ctx_);
        throw;
    }
}

VoiceChatCodec::~VoiceChatCodec() {
    for (const auto & graph : graphs_) gr_.release(uint64_t(graph.first));
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

void VoiceChatCodec::check_slot(int slot) const {
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error(std::string(kName) + ": " + name_of(slot) + " outside the codec's " + std::to_string(max_slots_) + " slots");
    }
}

void VoiceChatCodec::reset_slot(int slot) {
    check_slot(slot);
    for (ggml_tensor * state : state_) {
        if (!state) continue;
        const std::vector<float> zeros(size_t(state->ne[0]), 0.0f);
        ggml_backend_tensor_set(state, zeros.data(), size_t(slot) * state->nb[1], state->nb[1]);
    }
    std::fill(tail_[size_t(slot)].begin(), tail_[size_t(slot)].end(), 0.0f);
}

// The graph of a frame of codes of `items` conversations: their latents in, the magnitudes
// and phases of the frame's spectra out, the blocks' inputs read from and written to the slots' rows.
void VoiceChatCodec::build(int64_t items) {
    const Params & p = p_;
    const int64_t B = items, K = p.codec_kernel;
    size_t n_blocks = 0;
    for (const CodecStage & S : w_.stages) n_blocks += S.blocks.size();
    ggml_context * ctx = gr_.begin(uint64_t(items), 256 + 48 * n_blocks);
    Graph g;
    g.latent = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.latent, B);
    g.slots  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    ggml_set_input(g.latent);
    ggml_set_input(g.slots);

    std::vector<ggml_tensor *> stores;
    ggml_tensor * x = g.latent; // [channels, T * B], a conversation's time steps in a row
    int64_t T = 1;
    size_t  block = 0;
    for (size_t s = 0; s < w_.stages.size(); ++s) {
        const CodecStage & S = w_.stages[s];
        const int64_t r = S.up->ne[0], c = S.up->ne[1];
        x = ggml_reshape_4d(ctx, exact_product(ctx, up_[s], x), r, c, T, B); // a time step becomes r
        x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), c, r * T * B);
        T *= r;
        for (const CodecBlock & Bk : S.blocks) {
            ggml_tensor * u = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, x, c, T, B), 1, 0, 2, 3)); // [T, c, B]
            if (K > 1) {
                // the K - 1 inputs before the call in front, and the last K - 1 kept for the next
                ggml_tensor * state  = state_[block];
                ggml_tensor * before = ggml_reshape_3d(ctx, ggml_get_rows(ctx, state, g.slots), c, K - 1, B);
                u = ggml_concat(ctx, ggml_cont(ctx, ggml_permute(ctx, before, 1, 0, 2, 3)), u, 0);              // [K - 1 + T, c, B]
                ggml_tensor * last = ggml_cont(ctx, ggml_view_3d(ctx, u, K - 1, c, B, u->nb[1], u->nb[2], size_t(T) * ggml_element_size(u)));
                last = ggml_cont(ctx, ggml_permute(ctx, last, 1, 0, 2, 3));                                     // [c, K - 1, B]
                stores.push_back(ggml_set_rows(ctx, state, ggml_reshape_2d(ctx, last, c * (K - 1), B), g.slots));
            }
            // As a 2-D depthwise conv of height 1: one node with a batch axis, and float columns.
            ggml_tensor * h = ggml_conv_2d_dw_direct(ctx, ggml_reshape_4d(ctx, Bk.dw_w, K, 1, 1, c), ggml_reshape_4d(ctx, u, K - 1 + T, 1, c, B), 1,
                                                     1, 0, 0, 1, 1);                                           // [T, 1, c, B]
            h = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, h, T, c, B), 1, 0, 2, 3)), c, T * B);
            h = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, ggml_add(ctx, h, Bk.dw_b), kCodecNormEps), Bk.norm_w), Bk.norm_b);
            h = ggml_gelu_erf(ctx, ggml_add(ctx, exact_product(ctx, Bk.pw1_w, h), Bk.pw1_b));
            x = ggml_add(ctx, x, ggml_add(ctx, exact_product(ctx, Bk.pw2_w, h), Bk.pw2_b));
            ++block;
        }
    }
    g.out = exact_product(ctx, w_.out, x); // [n_fft + 2, T * B]
    ggml_set_output(g.out);
    g.gf = gr_.graph(g.out);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(g.gf, t);
    gr_.alloc(g.gf);
    g.generation   = gr_.generation(uint64_t(items));
    graphs_[items] = g;
}

void VoiceChatCodec::decode(const std::vector<CodecInput> & items, std::vector<float> & out) {
    metrics::Span span("codec");
    const Params & p = p_;
    const std::string name = kName;
    const size_t n = items.size(), n_cb = p.n_codebooks, latent = p.latent;
    if (n < 1 || n > size_t(max_slots_)) {
        throw std::logic_error(name + ": a codec call of " + std::to_string(n) + " items, it has " + std::to_string(max_slots_) + " slots");
    }
    // everything is checked before anything is written
    std::vector<bool>    taken(size_t(max_slots_), false);
    std::vector<float>   z(latent * n, 0.0f);
    std::vector<int32_t> slots(n);
    for (size_t i = 0; i < n; ++i) {
        const CodecInput & item = items[i];
        check_slot(item.slot);
        if (taken[size_t(item.slot)]) throw std::logic_error(name + ": " + name_of(item.slot) + " is in the codec call twice");
        taken[size_t(item.slot)] = true;
        if (!item.codes) throw std::logic_error(name + ": no codes for " + name_of(item.slot));
        slots[i] = item.slot;
        for (size_t c = 0; c < n_cb; ++c) {
            int32_t code = item.codes[c];
            if (std::find(control_.begin(), control_.end(), int64_t(code)) != control_.end()) code = silence_[c];
            if (code < 0 || code >= int64_t(p.codebook_size)) {
                throw std::logic_error(name + ": code " + std::to_string(code) + " of codebook " + std::to_string(c) + " for " + name_of(item.slot) +
                                       " is neither one of its " + std::to_string(p.codebook_size) + " rows nor a control code");
            }
            const float * row = codebooks_[c].data() + size_t(code) * latent;
            for (size_t k = 0; k < latent; ++k) z[i * latent + k] += row[k]; // the codebooks in their order
        }
    }

    {
        const auto it = graphs_.find(int64_t(n));
        if (it == graphs_.end() || it->second.generation != gr_.generation(uint64_t(n))) build(int64_t(n));
    }
    const Graph & g = graphs_.at(int64_t(n));
    ggml_backend_tensor_set(g.latent, z.data(), 0, ggml_nbytes(g.latent));
    ggml_backend_tensor_set(g.slots, slots.data(), 0, ggml_nbytes(g.slots));
    gr_.compute(g.gf);
    std::vector<float> spectra(ggml_nbytes(g.out) / sizeof(float)); // per item, per time step: magnitudes, then phases
    ggml_backend_tensor_get(g.out, spectra.data(), 0, ggml_nbytes(g.out));

    // A spectrum -> its frame of n_fft samples, held inside the window and weighed by it; the
    // frames, each hop samples after the one before, are added up with the slot's last ones in
    // front and divided by the squared windows over each sample.
    const size_t N = p.codec_n_fft, bins = N / 2 + 1, hop = p.codec_hop, T = spec_frames_;
    const size_t first = (N - hop) / 2 + keep_ / 2 * hop, per = T * hop;
    const double floor_of = std::log(double(kCodecMaxMagnitude));
    std::vector<float>  frames((keep_ + T) * N), sum((keep_ + T - 1) * hop + N);
    std::vector<double> real(bins), imag(bins);
    out.reserve(out.size() + n * per);
    for (size_t i = 0; i < n; ++i) {
        std::vector<float> & tail = tail_[size_t(items[i].slot)];
        std::copy(tail.begin(), tail.end(), frames.begin());
        for (size_t t = 0; t < T; ++t) {
            const float * column = spectra.data() + (i * T + t) * (2 * bins);
            for (size_t k = 0; k < bins; ++k) {
                // max * exp(-softplus(log(max) - m)): m for small magnitudes, under max for large ones
                const double x = floor_of - double(column[k]), soft = x > 20.0 ? x : std::log1p(std::exp(x));
                const double magnitude = double(kCodecMaxMagnitude) * std::exp(-soft), phase = double(column[bins + k]);
                real[k] = magnitude * std::cos(phase);
                imag[k] = magnitude * std::sin(phase);
            }
            float * frame = frames.data() + (keep_ + t) * N;
            for (size_t m = 0; m < N; ++m) {
                // the first and the last bin are real: only their cosines count
                double v = real[0] + (m % 2 ? -real[bins - 1] : real[bins - 1]);
                for (size_t k = 1; k + 1 < bins; ++k) v += 2.0 * (real[k] * cos_[m * bins + k] - imag[k] * sin_[m * bins + k]);
                const float w = window_[m];
                frame[m] = std::max(-w, std::min(w, float(v / double(N)))) * w;
            }
        }
        std::fill(sum.begin(), sum.end(), 0.0f);
        for (size_t f = 0; f < keep_ + T; ++f) {
            for (size_t m = 0; m < N; ++m) sum[f * hop + m] += frames[f * N + m];
        }
        for (size_t k = 0; k < per; ++k) out.push_back(sum[first + k] / envelope_[k]);
        std::copy(frames.end() - std::ptrdiff_t(keep_ * N), frames.end(), tail.begin());
    }
}

} // namespace vwedjat::nemotronlabs_voicechat_s2s_streaming
