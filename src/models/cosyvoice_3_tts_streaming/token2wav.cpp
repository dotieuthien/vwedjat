// Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
//               2025 Alibaba Inc (authors: Xiang Lyu, Bofan Zhou)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Streaming speech tokens -> PCM: the flow and HiFT on the chunk schedule of CosyVoice2Model.tts.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vwedjat::cosyvoice_3_tts_streaming {

void Token2Wav::reset_slot(int slot, const Speaker & speaker) {
    if (size_t(slot) >= slots_.size()) slots_.resize(size_t(slot) + 1);
    Slot & st  = slots_[size_t(slot)];
    st         = Slot{};
    st.speaker = &speaker;
    st.hop     = int(s_.p.chunk_tokens);
}

std::vector<float> Token2Wav::push(int slot, const std::vector<int32_t> & tokens) {
    if (size_t(slot) >= slots_.size() || !slots_[size_t(slot)].speaker) {
        throw std::logic_error("cosyvoice-3-tts-streaming: vocoder slot " + std::to_string(slot) + " used before reset_slot");
    }
    Slot & st = slots_[size_t(slot)];
    if (st.done) throw std::logic_error("cosyvoice-3-tts-streaming: vocoder tokens after the end of speech");
    bool end = false;
    for (int32_t t : tokens) {
        if (end) throw std::logic_error("cosyvoice-3-tts-streaming: vocoder tokens after the end of speech");
        if (t == kEndOfSpeech) end = true;
        else st.tokens.push_back(t);
    }

    const Params & p = s_.p;
    const int chunk = int(p.chunk_tokens), look = int(p.pre_lookahead_len);
    // The last call covers every token left, so it runs alone.
    if (end) {
        st.done = true;
        return step(st, int(st.tokens.size()), true);
    }
    // the first hop is padded so that the prompt and it make whole chunks of the DiT's mask
    const int n_prompt = int(st.speaker->speech_tokens.size());
    const int pad      = st.token_offset == 0 ? (chunk - n_prompt % chunk) % chunk : 0;
    const int avail    = int(st.tokens.size()) - st.token_offset - look;
    if (avail < st.hop + pad) return {};
    // One flow call a push: tokens that came while the vocoder was busy join the hop, in
    // whole chunks. Every call goes over all the tokens again, so a backlog costs one call
    // instead of several; whole chunks keep the frames given the same, as the mask is.
    const int hop = st.hop + pad + (avail - st.hop - pad) / chunk * chunk;
    const std::vector<float> pcm = step(st, st.token_offset + hop + look, false);
    st.token_offset += hop;
    st.hop = std::min(4 * chunk, 2 * st.hop);
    return pcm;
}

// The flow over the first n_tokens tokens, its frames from token_offset on appended to the
// mel; HiFT over the whole mel; the samples past those given.
std::vector<float> Token2Wav::step(Slot & st, int n_tokens, bool finalize) {
    const Params & p = s_.p;
    const std::vector<int32_t> tokens(st.tokens.begin(), st.tokens.begin() + n_tokens);
    const std::vector<float> mel = flow_.inference(*st.speaker, tokens, finalize);
    const size_t from = size_t(st.token_offset) * p.token_mel_ratio * p.n_mel;
    if (mel.size() > from) st.mel.insert(st.mel.end(), mel.begin() + std::ptrdiff_t(from), mel.end());

    // F0 drives the source's phase, which adds it up from the first frame: the frames already
    // given keep the F0 they were given with, so that the phase goes on where it was (the
    // reference recomputes F0 in double precision to the same end)
    const int64_t frames = int64_t(st.mel.size() / p.n_mel);
    if (frames <= (finalize ? 0 : hift_.lookahead_frames())) return {};
    std::vector<float> f0 = hift_.f0(st.mel, frames, finalize);
    std::copy(st.f0.begin(), st.f0.begin() + std::ptrdiff_t(std::min(st.f0.size(), f0.size())), f0.begin());
    st.f0 = f0;
    const std::vector<float> pcm = hift_.decode(st.mel, f0, finalize);
    if (int64_t(pcm.size()) <= st.speech_offset) return {};
    std::vector<float> out(pcm.begin() + st.speech_offset, pcm.end());
    st.speech_offset = int64_t(pcm.size());
    return out;
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
