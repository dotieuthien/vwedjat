// The user's words (the checkpoint's stt_model.rnnt_decoder and rnnt_joint): an RNN-T on the
// encoder's frames, a frame a call, beside the LLM. Every token its search emits belongs to
// the transcript. No stage runs it yet: the TODO is at the `thinker` stage's runner.

#include "models/nemotronlabs_voicechat_s2s_streaming/nemotronlabs_voicechat_s2s_streaming.hpp"

#include "core/graph.hpp"

#include <vwedjat/metrics.hpp>

#include <stdexcept>
#include <string>

namespace vwedjat::nemotronlabs_voicechat_s2s_streaming {

VoiceChatTranscript::VoiceChatTranscript(const Params & p, const layers::RnntWeights & w, const std::vector<std::string> & vocab,
                                         GraphRunner & gr, int max_slots)
    : p_(p), w_(w), frames_gr_(std::make_unique<GraphRunner>(gr.device())), decoder_(kName, p.rnnt, w, vocab, gr, max_slots),
      max_slots_(max_slots) {}

VoiceChatTranscript::~VoiceChatTranscript() = default;

void VoiceChatTranscript::check_slot(int slot) const {
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error(std::string(kName) + ": slot " + std::to_string(slot) + " outside the transcript decoder's " +
                               std::to_string(max_slots_) + " slots");
    }
}

void VoiceChatTranscript::reset_slot(int slot) {
    check_slot(slot);
    decoder_.reset_slot(slot);
}

std::string VoiceChatTranscript::text(int slot, const std::vector<int32_t> & tokens) {
    check_slot(slot);
    return decoder_.detokenize(slot, tokens);
}

std::vector<std::vector<int32_t>> VoiceChatTranscript::step(const std::vector<TranscriptInput> & items) {
    metrics::Span span("transcript");
    const int64_t B = int64_t(items.size()), n_enc = p_.rnnt.n_enc, J = p_.rnnt.joint_dim;
    if (B < 1 || B > max_slots_) {
        throw std::logic_error(std::string(kName) + ": a transcript call of " + std::to_string(B) + " items, the decoder has " +
                               std::to_string(max_slots_) + " slots");
    }
    std::vector<bool> taken(size_t(max_slots_), false);
    for (const TranscriptInput & item : items) {
        check_slot(item.slot);
        if (taken[size_t(item.slot)]) {
            throw std::logic_error(std::string(kName) + ": slot " + std::to_string(item.slot) + " is in the transcript call twice");
        }
        taken[size_t(item.slot)] = true;
        if (!item.enc) throw std::logic_error(std::string(kName) + ": slot " + std::to_string(item.slot) + " is given no frame");
    }

    // The decoder takes frames the joint network's encoder side has projected: a graph per number of items.
    Graph & graph = graphs_[B];
    const uint64_t key = uint64_t(B);
    if (!graph.gf || graph.generation != frames_gr_->generation(key)) {
        ggml_context * ctx = frames_gr_->begin(key, 16);
        graph.enc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_enc, B);
        ggml_set_input(graph.enc);
        graph.out = ggml_add(ctx, ggml_mul_mat(ctx, w_.joint_enc_w, graph.enc), w_.joint_enc_b); // [joint_dim, B]
        ggml_set_output(graph.out);
        graph.gf = frames_gr_->graph(graph.out);
        frames_gr_->alloc(graph.gf);
        graph.generation = frames_gr_->generation(key);
    }
    std::vector<float> frames(size_t(n_enc * B));
    for (int64_t b = 0; b < B; ++b) std::copy(items[size_t(b)].enc, items[size_t(b)].enc + n_enc, frames.begin() + std::ptrdiff_t(b * n_enc));
    ggml_backend_tensor_set(graph.enc, frames.data(), 0, ggml_nbytes(graph.enc));
    frames_gr_->compute(graph.gf);
    projected_.resize(size_t(J * B));
    ggml_backend_tensor_get(graph.out, projected_.data(), 0, ggml_nbytes(graph.out));

    std::vector<layers::RnntInput> decoder_items;
    for (int64_t b = 0; b < B; ++b) decoder_items.push_back({items[size_t(b)].slot, projected_.data() + b * J});
    std::vector<std::vector<int32_t>> emitted;
    decoder_.greedy(decoder_items, 1, &emitted);
    return emitted;
}

} // namespace vwedjat::nemotronlabs_voicechat_s2s_streaming
