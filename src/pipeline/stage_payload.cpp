#include <vwedjat/proto.hpp>

#include <algorithm>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace vwedjat {
namespace {

// for messages
std::string shown(const ParamValue & value) {
    std::ostringstream out;
    out.imbue(std::locale::classic()); // "0.5" whatever the locale of the process
    out << std::boolalpha;
    std::visit([&](const auto & v) { out << v; }, value);
    return out.str();
}

const ParamValue * find(const RequestParams & params, const ParamName & parameter) {
    const auto found = params.find(parameter.name);
    return found == params.end() ? nullptr : &found->second;
}

[[noreturn]] void wrong_type(const ParamName & parameter, const ParamValue & value, ParamType read_as) {
    throw std::logic_error("parameter " + parameter.name + " is '" + shown(value) + "', read as " + to_string(read_as));
}

template <typename T>
T read(const RequestParams & params, const ParamName & parameter, const T & otherwise, ParamType type) {
    const ParamValue * value = find(params, parameter);
    if (!value) return otherwise;
    if (const T * v = std::get_if<T>(value)) return *v;
    wrong_type(parameter, *value, type);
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

ParamType type_of(SpeechParameter parameter) {
    switch (parameter) {
        case SpeechParameter::Voice:
        case SpeechParameter::Language:
        case SpeechParameter::Instructions:      return ParamType::Text;
        case SpeechParameter::Seed:
        case SpeechParameter::TopK:
        case SpeechParameter::MaxNewTokens:      return ParamType::Integer;
        case SpeechParameter::Temperature:
        case SpeechParameter::TopP:
        case SpeechParameter::RepetitionPenalty:
        case SpeechParameter::Speed:             return ParamType::Number;
    }
    return ParamType::Text;
}

const char * to_string(ParamType type) {
    switch (type) {
        case ParamType::Boolean: return "boolean";
        case ParamType::Integer: return "integer";
        case ParamType::Number:  return "number";
        case ParamType::Text:    return "string";
    }
    return "?";
}

std::string text_param(const RequestParams & params, const ParamName & parameter, const std::string & otherwise) {
    return read<std::string>(params, parameter, otherwise, ParamType::Text);
}

double number_param(const RequestParams & params, const ParamName & parameter, double otherwise) {
    const ParamValue * value = find(params, parameter);
    if (value && std::holds_alternative<int64_t>(*value)) return double(std::get<int64_t>(*value));
    return read<double>(params, parameter, otherwise, ParamType::Number);
}

int64_t integer_param(const RequestParams & params, const ParamName & parameter, int64_t otherwise) {
    return read<int64_t>(params, parameter, otherwise, ParamType::Integer);
}

bool boolean_param(const RequestParams & params, const ParamName & parameter, bool otherwise) {
    return read<bool>(params, parameter, otherwise, ParamType::Boolean);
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
