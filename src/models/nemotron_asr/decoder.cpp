// RNNT decoder: predictor (LSTM over emitted tokens) + joint network.
// Greedy: per encoder frame, emit tokens until blank or max_symbols_per_step.
//
// Reference: NeMo-Speech.cpp (Apache-2.0), src/asr/decoders/
//   rnnt_modules.cpp (predictor, joint, language prompt fusion), rnnt_greedy_decoder.cpp

#include "models/nemotron_asr/nemotron_asr.hpp"

#include "core/model_loader.hpp"

#include <stdexcept>

namespace vwedjat::nemotron_asr {

DecoderWeights DecoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t h = p.pred_hidden, j = p.joint_dim, v = p.vocab_size;
    DecoderWeights w;
    w.embed = ml.require("decoder.prediction.embed.weight", {p.pred_embd, v});
    for (uint32_t i = 0; i < p.pred_layers; ++i) {
        const std::string pre = "decoder.prediction.dec_rnn.lstm.";
        const std::string l   = "_l" + std::to_string(i);
        const int64_t     in  = i == 0 ? p.pred_embd : h;
        w.lstm.push_back({
            ml.require(pre + "ih" + l + ".weight", {in, 4 * h}),
            ml.require(pre + "hh" + l + ".weight", {h, 4 * h}),
            ml.require(pre + "ih" + l + ".bias", {4 * h}),
            ml.require(pre + "hh" + l + ".bias", {4 * h}),
        });
    }
    w.joint_enc_w  = ml.require("joint.enc.weight", {p.n_embd, j});
    w.joint_enc_b  = ml.require("joint.enc.bias", {j});
    w.joint_pred_w = ml.require("joint.pred.weight", {h, j});
    w.joint_pred_b = ml.require("joint.pred.bias", {j});
    w.joint_out_w  = ml.require("joint.joint_net.2.weight", {j, v});
    w.joint_out_b  = ml.require("joint.joint_net.2.bias", {v});

    // language prompts: [encoder frame ; one-hot prompt] -> hidden (no hparam gives its size) -> n_embd
    if (p.n_prompts > 0) {
        w.prompt_w[0] = ml.require("prompt_kernel.0.weight", {p.n_embd + p.n_prompts, -1});
        const int64_t mid = w.prompt_w[0]->ne[1];
        w.prompt_b[0] = ml.require("prompt_kernel.0.bias", {mid});
        w.prompt_w[1] = ml.require("prompt_kernel.2.weight", {mid, p.n_embd});
        w.prompt_b[1] = ml.require("prompt_kernel.2.bias", {p.n_embd});
    }
    return w;
}

Decoder::Decoder(const Shared & s) : s_(s) {}

std::vector<std::vector<int32_t>> Decoder::greedy(const ScheduleBatch & batch) {
    (void) batch;
    // TODO: predictor state of item.slot, joint over the item's encoder frames
    throw std::logic_error("nemotron-asr: Decoder::greedy not implemented");
}

std::string Decoder::detokenize(const std::vector<int32_t> & tokens) const {
    (void) tokens;
    // TODO: join vocab pieces, "\xE2\x96\x81" (▁) -> space; drop the leading space of a stream
    throw std::logic_error("nemotron-asr: Decoder::detokenize not implemented");
}

void Decoder::reset_slot(int slot) {
    (void) slot;
    (void) s_;
    // TODO: reset the predictor state and the language prompt of this slot
}

} // namespace vwedjat::nemotron_asr
