#include <vwedjat/proto.hpp>

#include <algorithm>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace vwedjat {
namespace {

template <typename T>
T read_as(const RequestParams & params, SpeechParameter parameter, T otherwise, const char * type) {
    const auto found = params.find(to_string(parameter));
    if (found == params.end()) return otherwise;
    std::istringstream in(found->second);
    in.imbue(std::locale::classic()); // "0.5" whatever the locale of the process
    T out{};
    if (!(in >> out) || in.peek() != std::istringstream::traits_type::eof()) {
        throw std::logic_error(std::string("parameter ") + to_string(parameter) + " is '" + found->second + "', read as " + type);
    }
    return out;
}

} // namespace

const char * to_string(SpeechParameter parameter) {
    switch (parameter) {
        case SpeechParameter::Voice:             return "voice";
        case SpeechParameter::Language:          return "language";
        case SpeechParameter::Instructions:      return "instructions";
        case SpeechParameter::Seed:              return "seed";
        case SpeechParameter::Temperature:       return "temperature";
        case SpeechParameter::TopP:              return "top_p";
        case SpeechParameter::TopK:              return "top_k";
        case SpeechParameter::RepetitionPenalty: return "repetition_penalty";
        case SpeechParameter::MaxNewTokens:      return "max_new_tokens";
        case SpeechParameter::Speed:             return "speed";
    }
    return "?";
}

std::string text_param(const RequestParams & params, SpeechParameter parameter, const std::string & otherwise) {
    const auto found = params.find(to_string(parameter));
    return found == params.end() ? otherwise : found->second;
}

double number_param(const RequestParams & params, SpeechParameter parameter, double otherwise) {
    return read_as(params, parameter, otherwise, "a number");
}

int64_t integer_param(const RequestParams & params, SpeechParameter parameter, int64_t otherwise) {
    return read_as(params, parameter, otherwise, "an integer");
}

void StagePayload::append(const StagePayload & other) {
    pcm.insert(pcm.end(), other.pcm.begin(), other.pcm.end());
    tokens.insert(tokens.end(), other.tokens.begin(), other.tokens.end());
    text += other.text;
    features.insert(features.end(), other.features.begin(), other.features.end());
}

void StagePayload::append(StagePayload && other) {
    if (empty()) {
        *this = std::move(other);
    } else {
        append(static_cast<const StagePayload &>(other));
    }
}

StagePayload StagePayload::take_front(int64_t n_units) {
    if (n_units >= this->n_units()) { // all of it: the buffers move, no copy
        StagePayload all;
        std::swap(all, *this);
        return all;
    }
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
    n -= n_txt;

    const size_t n_feat = std::min(n, features.size());
    out.features.assign(features.begin(), features.begin() + n_feat);
    features.erase(features.begin(), features.begin() + n_feat);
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
