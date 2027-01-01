// POST /v1/audio/speech and GET /v1/audio/voices: complete audio, raw and SSE streams,
// the voice and the sampling fields down to the model's runner, and the refusal of what
// the server or the model does not support.

#include "speech_fixture.hpp"

#include "serve/api/protocol.hpp"
#include "serve/audio/audio.hpp"
#include "serve/audio/audio_encoder.hpp"
#include "serve/speech/speech_service.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using nlohmann::json;

// the JSON of every "data:" line
static std::vector<json> events(const std::string & body) {
    std::vector<json> out;
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t end = body.find("\n\n", pos);
        CHECK(end != std::string::npos && body.compare(pos, 6, "data: ") == 0);
        out.push_back(json::parse(body.substr(pos + 6, end - pos - 6)));
        pos = end + 2;
    }
    return out;
}

template <typename F>
static std::string logic_error(F && f) {
    try {
        f();
    } catch (const std::logic_error & e) {
        return e.what();
    }
    return "";
}

// what a runner reads of a request
static void test_typed_parameters() {
    const RequestParams params{{"voice", "lan"}, {"seed", 9223372036854775807}, {"temperature", 1e-5}, {"top_k", 20}, {"speed", 1.5},
                               {"num_steps", 32}, {"trim", true}}; // and two of the model's own
    BatchItem item{};
    CHECK(item.integer(SpeechParameter::Seed, 7) == 7 && item.text(SpeechParameter::Voice).empty()); // no request
    item.params = &params;
    CHECK(item.text(SpeechParameter::Voice) == "lan" && item.text(SpeechParameter::Language, "vi") == "vi");
    CHECK(item.integer(SpeechParameter::Seed, 0) == 9223372036854775807);
    CHECK(item.number(SpeechParameter::Temperature, 1.0) == 1e-5 && item.number(SpeechParameter::TopP, 0.9) == 0.9);
    CHECK(item.number(SpeechParameter::TopK, 0) == 20.0);
    CHECK(logic_error([&] { item.integer(SpeechParameter::Speed, 1); }).find("speed is '1.5'") != std::string::npos);
    CHECK(!logic_error([&] { item.number(SpeechParameter::Voice, 1); }).empty());
    CHECK(item.integer("num_steps", 10) == 32 && item.boolean("trim", false) && item.boolean("denoise", true) && item.number("cfg_scale", 3.5) == 3.5);
    CHECK(item.has("trim") && !item.has("denoise") && item.has(SpeechParameter::TopK) && !item.has(SpeechParameter::TopP));
    CHECK(logic_error([&] { item.text("trim"); }).find("trim is 'true', read as string") != std::string::npos);
    CHECK(!logic_error([&] { item.integer("trim", 1); }).empty() && !logic_error([&] { item.boolean("num_steps", true); }).empty());

    OmniRequest request; // what Model::check_request reads: the same
    CHECK(request.integer(SpeechParameter::TopK, 5) == 5);
    request.params = params;
    CHECK(request.text(SpeechParameter::Voice) == "lan" && request.integer(SpeechParameter::TopK, 5) == 20);
    CHECK(request.number(SpeechParameter::Speed, 1) == 1.5);
    CHECK(!logic_error([&] { request.integer(SpeechParameter::Speed, 1); }).empty());
    CHECK(request.integer("num_steps", 10) == 32 && request.boolean("trim", false));
}

// contradictions in what a model declares are found when it is loaded
static void test_check_speech_support() {
    SpeechSupport good{{"lan", "minh"}, {SpeechParameter::Seed}, {"vi"}, VoiceCloning{}};
    check_speech_support("m", good);
    check_speech_support("m", {});
    check_speech_support("m", {{}, {}, {}, VoiceCloning{true, true, true}});
    CHECK(logic_error([] { check_speech_support("m", {{"lan"}, {}, {}, VoiceCloning{true}}); }).find("without voices") != std::string::npos);
    CHECK(!logic_error([] { check_speech_support("m", {{"lan", "Lan"}}); }).empty());
    CHECK(!logic_error([] { check_speech_support("m", {{}, {SpeechParameter::Voice}}); }).empty());
    CHECK(!logic_error([] { check_speech_support("m", {{}, {SpeechParameter::Language}}); }).empty());

    // a parameter of the model's own has a name of its own
    const auto own = [](std::vector<ModelParameter> parameters) {
        SpeechSupport support;
        support.model_parameters = std::move(parameters);
        return logic_error([&] { check_speech_support("m", support); });
    };
    CHECK(own({{"num_steps", ParamType::Integer}, {"cfg_scale", ParamType::Number}}).empty());
    CHECK(!own({{"", ParamType::Integer}}).empty());
    CHECK(own({{"a", ParamType::Integer}, {"a", ParamType::Number}}).find("there twice") != std::string::npos);
    for (const char * field : {"model", "input", "voice", "response_format", "stream", "stream_format", "sample_rate", "language", "ref_audio",
                               "ref_text", "instructions", "seed", "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "speed"}) {
        CHECK(own({{field, ParamType::Text}}).find("a field of the API") != std::string::npos);
    }
}

// the rules of the model "strict", which the server does not know
static void strict_check(const OmniRequest & request) {
    const int64_t top_k = request.integer(SpeechParameter::TopK, 1);
    if (top_k < 1 || top_k > 6561) throw BadRequest("top_k", "'top_k' must be from 1 to 6561");
    if (request.number(SpeechParameter::Temperature, 1) == 0 && request.number(SpeechParameter::TopP, 1) != 1) {
        throw BadRequest("", "a 'temperature' of 0 leaves nothing for 'top_p'");
    }
    if (request.integer("num_steps", 1) < 1) throw BadRequest("num_steps", "'num_steps' must be from 1");
}

int main() {
    test_typed_parameters();
    test_check_speech_support();

    std::vector<ServedModel> models;
    models.push_back(serve_speller("plain", {}));
    models.push_back(serve_speller("voiced", {{"lan", "minh"}, {SpeechParameter::Seed, SpeechParameter::Temperature, SpeechParameter::TopP,
                                                                 SpeechParameter::TopK, SpeechParameter::Speed, SpeechParameter::Instructions},
                                             {"vi", "en-US"}}));
    SpeechSupport strict{{}, {SpeechParameter::Temperature, SpeechParameter::TopP, SpeechParameter::TopK}};
    strict.model_parameters = {{"num_steps", ParamType::Integer}, {"cfg_scale", ParamType::Number}, {"trim", ParamType::Boolean}, {"caption", ParamType::Text}};
    models.push_back(serve_speller("strict", strict, strict_check));

    httplib::Server app;
    create_app(app, models);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30);

    auto speak = [&](const json & body) { return cli.Post("/v1/audio/speech", body.dump(), "application/json"); };
    auto refused = [&](const json & body, const char * code, const char * param) {
        const auto r = speak(body);
        CHECK(r);
        const json error = json::parse(r->body).at("error");
        if (r->status != 400 || error.at("code") != code || error.at("param") != param) {
            std::fprintf(stderr, "%s: expected 400 %s %s, got %d %s\n", body.dump().substr(0, 200).c_str(), code, param, r->status,
                         error.dump().c_str());
            std::exit(1);
        }
        return error.at("message").get<std::string>();
    };
    auto params = [] {
        std::lock_guard<std::mutex> lock(g_mu);
        return g_params;
    };

    // a complete file, WAV unless asked otherwise
    const std::string pcm = encode_pcm16(std::vector<float>(3 * kRate / 4, 0.5f));
    {
        const auto r = speak({{"input", "abc"}});
        CHECK(r && r->status == 200);
        CHECK(r->get_header_value("Content-Type") == "audio/wav");
        CHECK(r->get_header_value("X-Sample-Rate") == "24000");
        CHECK(r->get_header_value("X-Channels") == "1" && r->get_header_value("X-Bit-Depth") == "16");
        CHECK(!r->get_header_value("X-Request-Id").empty());
        CHECK(r->body.size() == 44 + pcm.size() && r->body.substr(44) == pcm);
        CHECK(params().empty()); // nothing asked: the model's own defaults
        const auto raw = speak({{"input", "abc"}, {"response_format", "pcm"}});
        CHECK(raw && raw->status == 200 && raw->get_header_value("Content-Type") == "audio/pcm" && raw->body == pcm);
    }
    // streamed: the same samples, a WAV after a header that does not know its length
    {
        const auto wav = speak({{"input", "abc"}, {"stream", true}});
        CHECK(wav && wav->status == 200 && wav->get_header_value("Content-Type") == "audio/wav");
        CHECK(wav->get_header_value("Transfer-Encoding") == "chunked");
        CHECK(wav->body == wav_stream_header(kRate) + pcm);
        CHECK(decode_wav(wav->body).samples.size() == size_t(3 * kRate / 4));
        const auto raw = speak({{"input", "abc"}, {"stream", true}, {"response_format", "pcm"}});
        CHECK(raw && raw->status == 200 && raw->get_header_value("Content-Type") == "audio/pcm" && raw->body == pcm);
        CHECK(raw->get_header_value("X-Sample-Rate") == "24000");
    }
    // as events: the deltas together are the streamed file
    for (const char * format : {"wav", "pcm"}) {
        const auto r = speak({{"input", "abc"}, {"stream_format", "sse"}, {"response_format", format}});
        CHECK(r && r->status == 200 && r->get_header_value("Content-Type") == "text/event-stream");
        const std::vector<json> got = events(r->body);
        CHECK(got.size() == 4);
        std::string bytes;
        for (size_t i = 0; i < 3; ++i) {
            CHECK(got[i].at("type") == "speech.audio.delta");
            bytes += decode_base64(got[i].at("audio").get<std::string>());
        }
        CHECK(bytes == (format == std::string("wav") ? wav_stream_header(kRate) : "") + pcm);
        CHECK(got[3].at("type") == "speech.audio.done" && got[3].at("duration") == 0.75 && got[3].at("usage").is_null());
    }

    // failures: a status before the first audio; after it a cut stream, or an error event.
    // The model's own message stays in the log.
    for (const char * format : {"audio", "sse"}) {
        const auto r = speak({{"input", "!"}, {"stream", true}, {"stream_format", format}});
        CHECK(r && r->status == 500 && !r->get_header_value("X-Request-Id").empty());
        CHECK(json::parse(r->body).at("error").at("code") == "internal_error");
    }
    CHECK(!speak({{"input", "a!"}, {"stream", true}})); // an incomplete body
    {
        const auto r = speak({{"input", "a!"}, {"stream_format", "sse"}});
        CHECK(r && r->status == 200);
        const std::vector<json> got = events(r->body);
        CHECK(got.size() == 2 && got[0].at("type") == "speech.audio.delta");
        CHECK(got[1].at("type") == "error" && got[1].at("error").at("code") == "internal_error");
        CHECK(r->body.find("secret") == std::string::npos);
    }

    // The model refuses the request: a 400 with its message and the field, before the first
    // audio; after it a cut stream, or an error event.
    for (const char * format : {"audio", "sse"}) {
        for (const bool stream : {false, true}) {
            CHECK(refused({{"input", "?"}, {"stream", stream}, {"stream_format", format}}, "invalid_request", "input") == "speller does not say '?'");
        }
    }
    refused({{"input", "a?"}}, "invalid_request", "input"); // a complete file has not started yet
    CHECK(!speak({{"input", "a?"}, {"stream", true}}));
    {
        const std::vector<json> got = events(speak({{"input", "a?"}, {"stream_format", "sse"}})->body);
        CHECK(got.size() == 2 && got[1].at("type") == "error");
        CHECK(got[1].at("error").at("code") == "invalid_request" && got[1].at("error").at("param") == "input");
    }
    // its own rules, before a runner sees the request
    CHECK(speak({{"model", "strict"}, {"input", "a"}, {"top_k", 6561}})->status == 200);
    CHECK(params() == (RequestParams{{"top_k", 6561}}));
    CHECK(refused({{"model", "strict"}, {"input", "b"}, {"top_k", 6562}}, "invalid_request", "top_k") == "'top_k' must be from 1 to 6561");
    refused({{"model", "strict"}, {"input", "b"}, {"top_k", -1}, {"stream", true}}, "invalid_request", "top_k");
    {
        const auto r = speak({{"model", "strict"}, {"input", "b"}, {"temperature", 0}, {"top_p", 0.5}}); // no one field at fault
        CHECK(r && r->status == 400 && json::parse(r->body).at("error").at("param").is_null());
    }
    CHECK(params() == (RequestParams{{"top_k", 6561}}));
    {
        // also when the server is full: a 503 would have the client send it again
        models[2].admission = Admission::create(1, 0);
        const std::shared_ptr<void> running = models[2].admission->enter();
        refused({{"model", "strict"}, {"input", "b"}, {"top_k", 0}}, "invalid_request", "top_k");
        const auto r = speak({{"model", "strict"}, {"input", "b"}});
        CHECK(r && r->status == 503);
    }

    // The model's own parameters: of the type it gives them, next to the others. It alone has them.
    {
        models[2].admission = nullptr;
        const auto strict_speak = [&](json more) {
            more.update({{"model", "strict"}, {"input", "a"}});
            return more;
        };
        CHECK(speak(strict_speak({{"num_steps", 32}, {"cfg_scale", 3}, {"trim", false}, {"caption", "calm"}, {"top_k", 5}}))->status == 200);
        CHECK(params() == (RequestParams{{"num_steps", 32}, {"cfg_scale", 3.0}, {"trim", false}, {"caption", "calm"}, {"top_k", 5}}));
        CHECK(speak(strict_speak({{"num_steps", nullptr}}))->status == 200 && params().empty()); // as if absent
        CHECK(refused(strict_speak({{"num_steps", 2.5}}), "invalid_request", "num_steps") == "'num_steps' must be an integer of 64 bits");
        refused(strict_speak({{"num_steps", "32"}}), "invalid_request", "num_steps");
        refused(strict_speak({{"num_steps", true}}), "invalid_request", "num_steps");
        refused(strict_speak({{"cfg_scale", "high"}}), "invalid_request", "cfg_scale");
        CHECK(refused(strict_speak({{"trim", 1}}), "invalid_request", "trim") == "'trim' must be a boolean");
        refused(strict_speak({{"caption", json::array({"calm"})}}), "invalid_request", "caption");
        CHECK(refused(strict_speak({{"num_steps", 0}}), "invalid_request", "num_steps") == "'num_steps' must be from 1"); // its check_request()
        CHECK(refused(strict_speak({{"num_step", 1}}), "unsupported_parameter", "num_step").find("top_k, num_steps, cfg_scale") != std::string::npos);
        refused({{"model", "voiced"}, {"input", "a"}, {"num_steps", 32}}, "unsupported_parameter", "num_steps");
    }

    // the voice and the sampling fields reach the runner
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"voice", "minh"}, {"seed", 9223372036854775807}, {"temperature", 0.7}, {"top_k", 20}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "minh"}, {"seed", 9223372036854775807}, {"temperature", 0.7}, {"top_k", 20}}));
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"voice", {{"id", "lan"}}}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}}));
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"voice", "default"}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}})); // the runner is told which voice that is
    CHECK(speak({{"model", "voiced"}, {"input", "a"}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}}));

    // a voice the model does not have is never another speaker
    CHECK(refused({{"model", "voiced"}, {"input", "a"}, {"voice", "alloy"}}, "voice_not_found", "voice").find("lan, minh") != std::string::npos);
    refused({{"model", "plain"}, {"input", "a"}, {"voice", "lan"}}, "voice_not_found", "voice");
    refused({{"input", "a"}, {"voice", 3}}, "invalid_request", "voice");
    refused({{"input", "a"}, {"voice", {{"name", "lan"}}}}, "invalid_request", "voice");

    // a field that would not be applied is an error; one that asks for nothing is not
    refused({{"model", "plain"}, {"input", "a"}, {"seed", 1}}, "unsupported_parameter", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"max_new_tokens", 9}}, "unsupported_parameter", "max_new_tokens");
    refused({{"input", "a"}, {"temprature", 0.5}}, "unsupported_parameter", "temprature");
    refused({{"input", "a"}, {"speed", 1.5}}, "unsupported_parameter", "speed");
    refused({{"input", "a"}, {"instructions", "whisper"}}, "unsupported_parameter", "instructions");
    CHECK(speak({{"input", "a"}, {"speed", 1.0}, {"instructions", ""}, {"seed", nullptr}, {"voice", nullptr}})->status == 200);

    // speed, instructions and language, for a model that lists them
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"speed", 1.5}, {"instructions", "whisper"}, {"language", "vi-VN"}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}, {"speed", 1.5}, {"instructions", "whisper"}, {"language", "vi"}})); // as the model names it
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"speed", 1}, {"language", "EN-us"}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}, {"speed", 1.0}, {"language", "en-US"}})); // told that it was asked for
    refused({{"model", "voiced"}, {"input", "a"}, {"language", "en"}}, "invalid_request", "language"); // of which region?
    refused({{"model", "voiced"}, {"input", "a"}, {"language", "fr"}}, "invalid_request", "language");
    refused({{"model", "plain"}, {"input", "a"}, {"language", "vi"}}, "unsupported_parameter", "language");

    // another sample rate: the same length in time, complete or streamed
    for (bool stream : {false, true}) {
        const auto r = speak({{"input", "abc"}, {"sample_rate", 8000}, {"stream", stream}});
        CHECK(r && r->status == 200 && r->get_header_value("X-Sample-Rate") == "8000");
        const Audio audio = decode_wav(r->body);
        CHECK(audio.sample_rate == 8000 && audio.samples.size() == 6000);
        CHECK(std::fabs(audio.samples[3000] - 0.5f) < 1e-3f);
    }
    CHECK(speak({{"input", "a"}, {"sample_rate", kRate}, {"response_format", "pcm"}})->body == encode_pcm16(std::vector<float>(kRate / 4, 0.5f)));
    refused({{"input", "a"}, {"sample_rate", 11025}}, "invalid_request", "sample_rate");
    refused({{"input", "a"}, {"sample_rate", "8000"}}, "invalid_request", "sample_rate");

    // mp3 and opus: a build has them or says that it does not
    for (const char * format : {"mp3", "opus"}) {
        const std::vector<std::string> & formats = audio_formats();
        if (std::find(formats.begin(), formats.end(), format) == formats.end()) {
            CHECK(refused({{"input", "a"}, {"response_format", format}}, "invalid_request", "response_format").find("built without") != std::string::npos);
            continue;
        }
        const std::string start = format == std::string("mp3") ? "\xff" : "OggS";
        for (bool stream : {false, true}) {
            const auto r = speak({{"input", "abc"}, {"response_format", format}, {"stream", stream}});
            CHECK(r && r->status == 200 && r->get_header_value("Content-Type") == audio_content_type(format));
            CHECK(r->body.rfind(start, 0) == 0 && r->body.size() > 1000 && r->body.size() < pcm.size());
            CHECK(!r->has_header("X-Bit-Depth"));
        }
    }

    // values of another type; the range is the model's to check
    refused({{"model", "voiced"}, {"input", "a"}, {"seed", 9223372036854775808ull}}, "invalid_request", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"seed", 1.5}}, "invalid_request", "seed");
    refused({{"model", "voiced"}, {"input", "a"}, {"temperature", "hot"}}, "invalid_request", "temperature");
    refused({{"model", "voiced"}, {"input", "a"}, {"top_k", 2.5}}, "invalid_request", "top_k");
    CHECK(speak({{"model", "voiced"}, {"input", "a"}, {"seed", -1}, {"temperature", 2.5}, {"top_p", 0}, {"speed", 9}})->status == 200);
    CHECK(params() == (RequestParams{{"voice", "lan"}, {"seed", -1}, {"temperature", 2.5}, {"top_p", 0.0}, {"speed", 9.0}}));
    refused({{"input", "a"}, {"response_format", "flac"}}, "invalid_request", "response_format");
    refused({{"input", "a"}, {"stream_format", "json"}}, "invalid_request", "stream_format");
    refused({{"input", ""}}, "invalid_request", "input");
    refused({{"input", " \n\t"}}, "invalid_request", "input");

    // how long a text may be is the model's to say
    const std::string text(5000, 'a');
    CHECK(CreateSpeechRequest::from_json(json{{"input", text}, {"instructions", text}}.dump()).input == text);

    // the voices, and what /model_info says of each model
    {
        const auto r = cli.Get("/v1/audio/voices?model=voiced");
        CHECK(r && r->status == 200);
        CHECK(json::parse(r->body) == json({{"model", "voiced"}, {"default_voice", "lan"}, {"voices", {"lan", "minh"}},
                                            {"uploaded_voices", json::array()}}));
        const json plain = json::parse(cli.Get("/v1/audio/voices")->body); // the first model
        CHECK(plain.at("model") == "plain" && plain.at("default_voice") == "default" && plain.at("voices").empty());
        const json info = json::parse(cli.Get("/model_info")->body).at("models");
        CHECK(info.at(1).at("speech") == json({{"voices", {"lan", "minh"}}, {"default_voice", "lan"},
                                               {"parameters", {"seed", "temperature", "top_p", "top_k", "speed", "instructions"}},
                                               {"model_parameters", json::array()},
                                               {"languages", {"vi", "en-US"}}, {"voice_cloning", false}, {"speech_reference_required", false},
                                               {"speech_reference_text_required", false}, {"speech_reference_text_excludes_instructions", false}}));
        CHECK(info.at(2).at("speech").at("model_parameters") ==
              json::array({{{"name", "num_steps"}, {"type", "integer"}}, {{"name", "cfg_scale"}, {"type", "number"}},
                           {{"name", "trim"}, {"type", "boolean"}}, {{"name", "caption"}, {"type", "string"}}}));
        const json fields = json::parse(cli.Get("/openapi.json")->body)
                                .at("paths").at("/v1/audio/speech").at("post").at("requestBody").at("content").at("application/json").at("schema").at("properties");
        CHECK(fields.at("num_steps") == json({{"type", "integer"}, {"description", "Only for strict"}}) && fields.at("top_k").at("type") == "integer");
    }

    app.stop();
    server.join();
    for (ServedModel & m : models) {
        m.client.reset();
        m.runner->stop();
    }

    // no model that speaks
    std::vector<ServedModel> none;
    httplib::Server empty;
    create_app(empty, none);
    const int empty_port = empty.bind_to_any_port("127.0.0.1");
    std::thread empty_server([&] { empty.listen_after_bind(); });
    const auto r = httplib::Client("127.0.0.1", empty_port).Get("/v1/audio/voices");
    CHECK(r && r->status == 404 && json::parse(r->body).at("error").at("code") == "model_not_found");
    empty.stop();
    empty_server.join();

    std::printf("test_speech: ok\n");
    return 0;
}
