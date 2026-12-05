#include <vwedjat/proto.hpp>

#include <algorithm>

namespace vwedjat {

void StagePayload::append(const StagePayload & other) {
    pcm.insert(pcm.end(), other.pcm.begin(), other.pcm.end());
    tokens.insert(tokens.end(), other.tokens.begin(), other.tokens.end());
    text += other.text;
}

StagePayload StagePayload::take_front(int64_t n_units) {
    // one field is in use, so taking from each in turn takes from that one
    StagePayload out;
    auto n = size_t(std::max<int64_t>(n_units, 0));

    const size_t n_pcm = std::min(n, pcm.size());
    out.pcm.assign(pcm.begin(), pcm.begin() + n_pcm);
    pcm.erase(pcm.begin(), pcm.begin() + n_pcm);
    n -= n_pcm;

    const size_t n_tok = std::min(n, tokens.size());
    out.tokens.assign(tokens.begin(), tokens.begin() + n_tok);
    tokens.erase(tokens.begin(), tokens.begin() + n_tok);
    n -= n_tok;

    // TODO: never split a UTF-8 character (Simple takes whole requests, so not needed yet)
    const size_t n_txt = std::min(n, text.size());
    out.text = text.substr(0, n_txt);
    text.erase(0, n_txt);
    return out;
}

const char * to_string(RequestState state) {
    switch (state) {
        case RequestState::Pending:   return "pending";
        case RequestState::Running:   return "running";
        case RequestState::Completed: return "completed";
        case RequestState::Failed:    return "failed";
        case RequestState::Aborted:   return "aborted";
    }
    return "unknown";
}

} // namespace vwedjat
