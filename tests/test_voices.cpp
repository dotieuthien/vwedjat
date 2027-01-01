// Voice cloning over HTTP: a recording in the request (ref_audio), and voices that clients
// upload (POST, GET, DELETE /v1/audio/voices), which outlive the server.

#include "speech_fixture.hpp"

#include "core/reference_encoder.hpp"
#include "core/safetensors_loader.hpp"
#include "core/speaker_cache.hpp"
#include "serve/audio/audio.hpp"
#include "serve/speech/sha256.hpp"
#include "serve/speech/speaker_sample_store.hpp"
#include "serve/speech/speech_service.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>

using nlohmann::json;
namespace fs = std::filesystem;

static std::string recording(double seconds, int rate) {
    return encode_wav(std::vector<float>(size_t(seconds * rate), 0.25f), rate);
}
static std::string data_url(const std::string & wav) { return "data:audio/wav;base64," + encode_base64(wav); }

// a server over `models`, with or without a folder for voices
struct TestServer {
    httplib::Server app;
    std::thread     thread;
    int             port = 0;

    TestServer(std::vector<ServedModel> & models, const std::string & dir) {
        create_app(app, models, false, dir.empty() ? nullptr : std::make_unique<SpeakerSampleStore>(dir));
        port = app.bind_to_any_port("127.0.0.1");
        CHECK(port > 0);
        thread = std::thread([this] { app.listen_after_bind(); });
        app.wait_until_ready();
    }
    ~TestServer() {
        app.stop();
        thread.join();
    }

    httplib::Result speak(const json & body) const {
        return httplib::Client("127.0.0.1", port).Post("/v1/audio/speech", body.dump(), "application/json");
    }
    httplib::Result upload(const std::string & name, const std::string & wav, httplib::UploadFormDataItems more = {}) const {
        more.push_back({"name", name, "", ""});
        more.push_back({"consent", "signed 2026-12-30", "", ""});
        more.push_back({"audio_sample", wav, "voice.wav", "audio/wav"});
        return httplib::Client("127.0.0.1", port).Post("/v1/audio/voices", more);
    }
    httplib::Result remove(const std::string & id) const { return httplib::Client("127.0.0.1", port).Delete("/v1/audio/voices/" + id); }
    json voices(const std::string & model) const {
        return json::parse(httplib::Client("127.0.0.1", port).Get("/v1/audio/voices?model=" + model)->body);
    }
};

static void refused(const httplib::Result & r, int status, const char * code, const char * param = nullptr) {
    CHECK(r);
    const json error = json::parse(r->body).at("error");
    if (r->status != status || error.at("code") != code || error.at("param") != (param ? json(param) : json(nullptr))) {
        std::fprintf(stderr, "expected %d %s %s, got %d %s\n", status, code, param ? param : "-", r->status, error.dump().c_str());
        std::exit(1);
    }
}

static SpeakerReference speaker() {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_speaker;
}

static std::shared_ptr<const StagePayload> artifact(size_t floats) {
    StagePayload p;
    p.features.assign(floats, 1.0f);
    return std::make_shared<const StagePayload>(std::move(p));
}

static void test_speaker_cache() {
    SpeakerArtifactCache cache(100 * sizeof(float));
    const SpeakerCacheKey a{1, "a"}, a2{2, "a"}, b{1, "b"}, c{1, "c"};
    cache.put(a, artifact(40));
    cache.put(b, artifact(40));
    CHECK(cache.get(a) && cache.get(a)->features.size() == 40 && !cache.get(a2) && !cache.get(c));
    cache.put(c, artifact(40)); // full: b was used least recently
    CHECK(cache.get(a) && !cache.get(b) && cache.get(c) && cache.bytes() == 80 * sizeof(float));
    cache.put(a, artifact(10)); // replaced
    CHECK(cache.bytes() == 50 * sizeof(float));
    cache.put(b, artifact(101));
    cache.put({1, ""}, artifact(1));
    CHECK(!cache.get(b) && !cache.get({1, ""}) && cache.get(c));

    cache.put(a2, artifact(10));
    cache.clear_voice("a"); // for every service
    CHECK(!cache.get(a) && !cache.get(a2) && cache.get(c));
    cache.put(a, artifact(10)); // from a request that was running
    CHECK(!cache.get(a) && cache.bytes() == 40 * sizeof(float));
    cache.put({2, "c"}, artifact(10));
    cache.clear_service(1);
    CHECK(!cache.get(c) && cache.get({2, "c"}) && cache.bytes() == 10 * sizeof(float));
}

static void test_reference_encoder() {
    using Speakers = ReferenceEncodeService::Speakers;
    // what a model computes: here the length of the recording
    std::vector<std::string> encoded;
    const auto encode = [&](const Speakers & recordings) {
        std::vector<StagePayload> out(recordings.size());
        for (size_t i = 0; i < recordings.size(); ++i) {
            encoded.push_back(recordings[i]->id);
            out[i].tokens = {int32_t(recordings[i]->pcm.size())};
        }
        return out;
    };
    const auto lengths = [](const std::vector<ReferenceEncodeService::Artifact> & artifacts) {
        std::vector<int32_t> out;
        for (const auto & a : artifacts) out.push_back(a ? a->tokens.at(0) : -1);
        return out;
    };
    const SpeakerReference a{{0, 0}, "", "enc-a"}, b{{0, 0, 0}, "", "enc-b"}, c{{0}, "", "enc-c"}, no_id{{0, 0, 0, 0}, "", ""};
    ReferenceEncodeService service;
    CHECK(lengths(service.get_or_encode({&a}, encode)) == std::vector<int32_t>{2});
    // one that is known, one there twice, a request without a recording: in order, and each encoded once
    CHECK((lengths(service.get_or_encode({&b, nullptr, &a, &b, &c}, encode)) == std::vector<int32_t>{3, -1, 2, 3, 1}));
    CHECK((encoded == std::vector<std::string>{"enc-a", "enc-b", "enc-c"}));
    CHECK(lengths(service.get_or_encode({nullptr}, encode)) == std::vector<int32_t>{-1} && service.get_or_encode({}, encode).empty());
    CHECK((lengths(service.get_or_encode({&no_id, &no_id}, encode)) == std::vector<int32_t>{4, 4}) && encoded.size() == 5);
    {
        ReferenceEncodeService other; // of another model: not the same artifacts
        CHECK(lengths(other.get_or_encode({&a}, encode)) == std::vector<int32_t>{2} && encoded.size() == 6);
    }

    // a failure is not kept
    const SpeakerReference d{{0}, "", "enc-d"};
    for (const bool wrong_count : {false, true}) {
        bool failed = false;
        try {
            service.get_or_encode({&d}, [&](const Speakers &) {
                if (!wrong_count) throw std::runtime_error("no memory");
                return std::vector<StagePayload>(2);
            });
        } catch (const std::logic_error &) {
            failed = wrong_count;
        } catch (const std::runtime_error &) {
            failed = !wrong_count;
        }
        CHECK(failed);
    }
    CHECK(lengths(service.get_or_encode({&d}, encode)) == std::vector<int32_t>{1});

    // together: one encodes, the others get its result, or its failure
    for (const bool fails : {false, true}) {
        const std::string id = fails ? "enc-fails" : "enc-shared";
        std::atomic<int> calls{0}, got{0}, errors{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([&] {
                try {
                    const auto artifact = service.get_or_encode(id, [&] {
                        ++calls;
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        if (fails) throw std::runtime_error("no memory");
                        StagePayload p;
                        p.tokens = {5};
                        return p;
                    });
                    if (artifact->tokens.at(0) == 5) ++got;
                } catch (const std::runtime_error &) {
                    ++errors;
                }
            });
        }
        for (std::thread & t : threads) t.join();
        CHECK(fails ? errors == 8 : (calls == 1 && got == 8)); // a thread that starts after a failure tries again
    }

    // a voice deleted while it is encoded: the request goes on, nothing is kept
    int calls = 0;
    const auto deleted = [&] {
        ++calls;
        speaker_artifact_cache().clear_voice("enc-deleted");
        return StagePayload{};
    };
    CHECK(service.get_or_encode("enc-deleted", deleted) && service.get_or_encode("enc-deleted", deleted) && calls == 2);
}

static void test_sha256() { // FIPS 180-4 examples, and the padding around a block
    CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(sha256_hex(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

// the service without a server: what any speech endpoint gets from it
static void test_speech_service(std::vector<ServedModel> & models, const std::string & dir) {
    SpeechService service(models, std::make_unique<SpeakerSampleStore>(dir));
    service.upload_voice({"Mai", "yes", "chào", recording(2, 16000)});
    try { // whoever calls it
        service.upload_voice({"nobody", "", "", recording(2, 16000)});
        CHECK(false);
    } catch (const ProtocolError & e) {
        CHECK(e.param == "consent");
    }

    auto body = CreateSpeechRequest::from_json(json({{"model", "cloner"}, {"input", "abc"}, {"voice", "mai"}}).dump());
    const auto built = service.build_generate_request(body);
    CHECK(built.model == &models[0] && built.request.inputs.text == "abc" && !built.request.params.count("voice"));
    CHECK(built.request.speaker && built.request.speaker->pcm.size() == size_t(2 * kRate) && built.request.speaker->text == "chào");

    fs::remove(fs::path(dir) / "voice-mai.safetensors"); // it is prepared once, not read again
    body = CreateSpeechRequest::from_json(json({{"model", "cloner"}, {"input", "abc"}, {"voice", "mai"}}).dump());
    const auto again = service.build_generate_request(body);
    CHECK(again.request.speaker->pcm == built.request.speaker->pcm && again.request.speaker->id == built.request.speaker->id);

    body = CreateSpeechRequest::from_json(json({{"model", "cloner"}, {"input", "abc"}, {"voice", "lan"}}).dump());
    const auto own = service.build_generate_request(body);
    CHECK(!own.request.speaker && own.request.text("voice") == "lan");

    service.delete_voice("Mai");
    body = CreateSpeechRequest::from_json(json({{"model", "cloner"}, {"input", "abc"}, {"voice", "mai"}}).dump());
    std::string code;
    try {
        service.build_generate_request(body);
    } catch (const ProtocolError & e) {
        code = e.code;
    }
    CHECK(code == "voice_not_found");
}

static void test_reference_rates(const std::string & dir) {
    SpeakerSampleStore store(dir);
    store.upload({"rates", "yes", "", recording(2, 48000)});
    for (int i = 0; i < 2; ++i) { // models of two rates do not get each other's
        CHECK(store.resolve_reference("rates", 24000)->pcm.size() == 48000);
        CHECK(store.resolve_reference("rates", 16000)->pcm.size() == 32000);
    }
    CHECK(store.remove("rates") && !store.resolve_reference("rates", 24000));
}

// one file for each voice, that other programs read too
static void test_voice_files(const fs::path & dir) {
    const auto files = [&] {
        std::vector<std::string> names;
        for (const auto & entry : fs::directory_iterator(dir)) names.push_back(entry.path().filename().string());
        return names;
    };
    const fs::path path = dir / "voice-mai.safetensors";
    std::string first;
    {
        SpeakerSampleStore store(dir.string());
        CHECK(!store.upload({"Mai", "signed", "chào", recording(2, 16000)}).replaced);
        CHECK(files() == std::vector<std::string>{"voice-mai.safetensors"});
        std::ifstream in(path, std::ios::binary);
        const SafetensorsHeader h = read_safetensors_header(in, "voice");
        in.close(); // Windows does not replace a file that is open
        CHECK(h.tensors.at("audio") == json({{"dtype", "F32"}, {"shape", {32000}}, {"data_offsets", {0, 128000}}}));
        CHECK(h.data_start % 8 == 0 && fs::file_size(path) == h.data_start + 128000);
        const json & m = h.tensors.at("__metadata__");
        CHECK(m.at("name") == "Mai" && m.at("consent") == "signed" && m.at("ref_text") == "chào" && m.at("sample_rate") == "16000");
        const auto mai = store.resolve_reference("mai", 16000);
        CHECK(mai->pcm == decode_wav(recording(2, 16000)).samples && mai->text == "chào");
        first = mai->id;

        // the same name again: the new recording, under the name as it is now written
        speaker_artifact_cache().put({0, first}, artifact(4)); // as of a model
        const auto again = store.upload({"MAI", "signed again", "", recording(3, 16000)});
        CHECK(again.replaced && again.voice.name == "MAI" && store.list().size() == 1 && store.list()[0].consent == "signed again");
        CHECK(!speaker_artifact_cache().get({0, first}) && files().size() == 1);
        const auto now = store.resolve_reference("mai", 16000);
        CHECK(now->pcm.size() == 48000 && now->text.empty() && now->id != first);
        first = now->id;

        // one that cannot be written leaves the voice as it was
        const fs::path aside = dir.string() + "_aside";
        fs::rename(dir, aside);
        bool failed = false;
        try {
            store.upload({"mai", "yes", "", recording(2, 16000)});
        } catch (const std::runtime_error &) {
            failed = true;
        }
        fs::rename(aside, dir);
        CHECK(failed && store.list()[0].name == "MAI" && store.resolve_reference("mai", 24000)->id == first);
    }

    // what a server that stopped, or a disk, left: only whole voices are there
    std::ifstream in(path, std::ios::binary);
    const std::string whole{std::istreambuf_iterator<char>(in), {}};
    in.close();
    const auto put = [&](const char * name, const std::string & bytes) { std::ofstream(dir / name, std::ios::binary) << bytes; };
    put("voice-mai.0123.part", whole);
    put("voice-cut.safetensors", whole.substr(0, whole.size() - 4));
    put("voice-header.safetensors", whole.substr(0, 40));
    put("voice-empty.safetensors", "");
    put("voice-other.safetensors", whole); // it names MAI
    put("notes.part", "not of this server");
    const SpeakerSampleStore store(dir.string());
    CHECK(store.list().size() == 1 && store.list()[0].name == "MAI" && store.resolve_reference("mai", 16000)->id == first);
    CHECK(!fs::exists(dir / "voice-mai.0123.part") && fs::exists(dir / "notes.part"));
    fs::remove_all(dir);
}

// a voice replaced while requests use it: each gets a recording with the text of that recording
static void test_replaced_while_used(const fs::path & dir) {
    {
        SpeakerSampleStore store(dir.string());
        const auto upload = [&](int seconds) { store.upload({"mai", "yes", std::to_string(seconds), recording(seconds, 8000)}); };
        upload(1);
        std::atomic<bool> stop{false};
        std::atomic<int>  wrong{0}, seen{0};
        std::vector<std::thread> threads;
        for (int i = 0; i < 4; ++i) {
            threads.emplace_back([&] {
                while (!stop) {
                    const auto mai = store.resolve_reference("mai", 8000);
                    if (!mai || mai->pcm.size() != size_t(std::stoi(mai->text)) * 8000) ++wrong;
                    ++seen;
                }
            });
        }
        for (int i = 0; i < 60; ++i) upload(1 + i % 3);
        stop = true;
        for (std::thread & t : threads) t.join();
        CHECK(wrong == 0 && seen > 0);
    }
    fs::remove_all(dir);
}

int main() {
    test_speaker_cache();
    test_reference_encoder();
    test_sha256();

    std::vector<ServedModel> models;
    SpeechSupport cloner;
    cloner.voices        = {"lan"};
    cloner.voice_cloning = VoiceCloning{};
    models.push_back(serve_speller("cloner", cloner));
    models.push_back(serve_speller("plain", {}));
    SpeechSupport needy; // no voice of its own
    needy.parameters    = {SpeechParameter::Instructions};
    needy.voice_cloning = VoiceCloning{true, true, true};
    models.push_back(serve_speller("needy", needy));

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::temp_directory_path() / ("vwedjat_test_voices_" + std::to_string(stamp));
    test_voice_files(dir);
    test_replaced_while_used(dir);
    test_speech_service(models, dir.string());
    test_reference_rates(dir.string());
    std::string first_id;
    {
        const TestServer s(models, dir.string());

        // a recording in the request, at the model's rate when it gets there
        CHECK(s.speak({{"input", "a"}, {"ref_audio", data_url(recording(4, 16000))}, {"ref_text", "xin chào"}})->status == 200);
        SpeakerReference got = speaker();
        CHECK(got.pcm.size() == size_t(4 * kRate) && std::fabs(got.pcm[size_t(2 * kRate)] - 0.25f) < 1e-3f);
        CHECK(got.text == "xin chào");
        const std::string inline_id = got.id; // the same recording and text, the same speaker
        CHECK(!inline_id.empty());
        CHECK(s.speak({{"input", "b"}, {"ref_audio", data_url(recording(4, 16000))}, {"ref_text", "xin chào"}})->status == 200);
        CHECK(speaker().id == inline_id);
        CHECK(s.speak({{"input", "a"}, {"ref_audio", data_url(recording(4, 16000))}, {"ref_text", "chào"}})->status == 200);
        CHECK(speaker().id != inline_id);
        CHECK(s.speak({{"input", "a"}, {"ref_audio", data_url(recording(5, 16000))}, {"ref_text", "xin chào"}})->status == 200);
        CHECK(speaker().id != inline_id);
        CHECK(s.speak({{"input", "a"}})->status == 200);
        CHECK(speaker().pcm.empty()); // the next request has none

        const std::string good = data_url(recording(4, 16000));
        refused(s.speak({{"model", "plain"}, {"input", "a"}, {"ref_audio", good}}), 400, "unsupported_parameter", "ref_audio");
        refused(s.speak({{"input", "a"}, {"ref_audio", good}, {"voice", "lan"}}), 400, "invalid_request", "voice");
        refused(s.speak({{"input", "a"}, {"ref_text", "xin chào"}}), 400, "invalid_request", "ref_text");
        for (const std::string & bad : {std::string("https://example.com/a.wav"), std::string("file:///etc/passwd"), std::string("/etc/passwd"),
                                        std::string("data:audio/wav;base64,***"), data_url("not a wav"), data_url(recording(0.9, 16000)),
                                        data_url(encode_wav(std::vector<float>(64000, 0.0f), 16000)),
                                        data_url(recording(30.1, 16000)), data_url(recording(4, 4000))}) {
            refused(s.speak({{"input", "a"}, {"ref_audio", bad}}), 400, "invalid_audio", "ref_audio");
        }

        // what the model needs is asked for before it runs
        refused(s.speak({{"model", "needy"}, {"input", "a"}}), 400, "invalid_request", "ref_audio");
        refused(s.speak({{"model", "needy"}, {"input", "a"}, {"ref_audio", good}}), 400, "invalid_request", "ref_text");
        refused(s.speak({{"model", "needy"}, {"input", "a"}, {"ref_audio", good}, {"ref_text", "b"}, {"instructions", "slow"}}), 400,
                "invalid_request", "instructions");
        CHECK(s.speak({{"model", "needy"}, {"input", "a"}, {"ref_audio", good}, {"ref_text", "b"}})->status == 200);
        CHECK(s.voices("needy").at("default_voice").is_null());

        // upload, list, use
        const auto r = s.upload("Mai-01", recording(3, 48000), {{"ref_text", "chào bạn", "", ""}});
        CHECK(r && r->status == 200);
        const json voice = json::parse(r->body);
        CHECK(voice.at("object") == "audio.voice" && voice.at("id") == "Mai-01" && voice.at("type") == "audio_sample");
        CHECK(voice.at("created_at").get<int64_t>() > 0);
        const json listed = s.voices("cloner");
        CHECK(listed.at("voices") == json({"lan", "Mai-01"}) && listed.at("uploaded_voices").size() == 1);
        CHECK(listed.at("uploaded_voices")[0] ==
              json({{"id", "Mai-01"}, {"name", "Mai-01"}, {"consent", "signed 2026-12-30"}, {"created_at", voice.at("created_at")},
                    {"file_size", recording(3, 48000).size()}, {"mime_type", "audio/wav"}, {"ref_text", "chào bạn"}}));
        CHECK(s.voices("plain").at("uploaded_voices").empty()); // it cannot speak with it
        CHECK(s.speak({{"input", "a"}, {"voice", "Mai-01"}})->status == 200);
        got = speaker();
        CHECK(got.pcm.size() == size_t(3 * kRate) && got.text == "chào bạn" && !got.id.empty());
        first_id = got.id;
        CHECK(s.speak({{"input", "a"}, {"voice", {{"id", "Mai-01"}}}})->status == 200);
        CHECK(speaker().id == first_id); // the same voice, for a model that keeps what it computed
        refused(s.speak({{"model", "plain"}, {"input", "a"}, {"voice", "Mai-01"}}), 400, "voice_not_found", "voice");
        CHECK(s.speak({{"input", "a"}, {"voice", "mai-01"}})->status == 200); // whatever its case
        CHECK(speaker().id == first_id);
        CHECK(s.speak({{"input", "a"}, {"voice", "LAN"}})->status == 200);
        {
            std::lock_guard<std::mutex> lock(g_mu);
            CHECK(text_param(g_params, "voice") == "lan"); // as the model spells it
        }

        // the name again: replaced, and the client is told
        CHECK(!voice.contains("warning"));
        const auto again = s.upload("mai-01", recording(2, 48000));
        CHECK(again && again->status == 200 && json::parse(again->body).at("warning") == "Voice 'mai-01' overwritten");
        CHECK(s.voices("cloner").at("voices") == json({"lan", "mai-01"}));
        CHECK(s.speak({{"input", "a"}, {"voice", "Mai-01"}})->status == 200);
        CHECK(speaker().id != first_id && speaker().pcm.size() == size_t(2 * kRate) && speaker().text.empty());
        CHECK(json::parse(s.upload("Mai-01", recording(3, 48000), {{"ref_text", "chào bạn", "", ""}})->body).contains("warning"));
        CHECK(s.speak({{"input", "a"}, {"voice", "Mai-01"}})->status == 200);
        first_id = speaker().id;

        refused(s.upload("Lan", recording(3, 16000)), 409, "voice_exists", "name");
        for (const char * bad : {"../evil", "a/b", "a b", "a.b", "default", "\xc3\xa0"}) {
            refused(s.upload(bad, recording(3, 16000)), 400, "invalid_request", "name");
        }
        CHECK(!fs::exists(dir.parent_path() / "evil.safetensors"));
        refused(s.upload("short", recording(0.9, 16000)), 400, "invalid_audio", "audio_sample");
        refused(s.upload("big", std::string(kMaxReferenceBytes + 1, 'x')), 400, "invalid_audio", "audio_sample");
        refused(s.upload("typo", recording(3, 16000), {{"ref_txt", "a", "", ""}}), 400, "unsupported_parameter", "ref_txt");
        refused(s.upload("latin", recording(3, 16000), {{"ref_text", "ch\xe0o", "", ""}}), 400, "invalid_request", "ref_text");
        refused(httplib::Client("127.0.0.1", s.port).Post("/v1/audio/voices", httplib::UploadFormDataItems{
                    {"name", "x", "", ""}, {"audio_sample", recording(3, 16000), "a.wav", "audio/wav"}}), 400, "invalid_request", "consent");
        CHECK(s.voices("cloner").at("uploaded_voices").size() == 1); // none of those was kept
    }
    {
        const TestServer s(models, dir.string()); // started again: the voice is there
        CHECK(s.speak({{"input", "a"}, {"voice", "Mai-01"}})->status == 200);
        CHECK(speaker().id == first_id);

        refused(s.remove("lan"), 404, "voice_not_found", "id"); // the model's own
        refused(s.remove("%ff"), 404, "voice_not_found", "id"); // not UTF-8, quoted in the message
        const SpeakerCacheKey key{0, first_id}; // as of a model
        speaker_artifact_cache().put(key, artifact(4));
        CHECK(speaker_artifact_cache().get(key));
        const auto r = s.remove("mai-01");
        CHECK(r && r->status == 200);
        CHECK(!speaker_artifact_cache().get(key));
        CHECK(json::parse(r->body) == json({{"id", "mai-01"}, {"object", "audio.voice.deleted"}, {"deleted", true}}));
        refused(s.remove("Mai-01"), 404, "voice_not_found", "id");
        refused(s.speak({{"input", "a"}, {"voice", "Mai-01"}}), 400, "voice_not_found", "voice");
        CHECK(fs::is_empty(dir));

        // the name again, with another recording: not the voice a model may still hold
        CHECK(s.upload("Mai-01", recording(3, 16000))->status == 200);
        CHECK(s.speak({{"input", "a"}, {"voice", "Mai-01"}})->status == 200);
        CHECK(speaker().id != first_id);
    }
    { // no folder: uploads are off, and a voice in the request still works
        const TestServer s(models, "");
        refused(s.upload("x", recording(3, 16000)), 403, "uploads_disabled");
        refused(s.remove("x"), 403, "uploads_disabled");
        CHECK(s.speak({{"input", "a"}, {"ref_audio", data_url(recording(4, 16000))}})->status == 200);
    }
    fs::remove_all(dir);

    for (ServedModel & m : models) {
        m.client.reset();
        m.runner->stop();
    }
    std::vector<ServedModel> plain;
    plain.push_back(serve_speller("plain", {}));
    {
        const TestServer s(plain, dir.string());
        refused(s.upload("x", recording(3, 16000)), 404, "model_not_found"); // nothing could use it
    }
    fs::remove_all(dir);
    plain[0].client.reset();
    plain[0].runner->stop();

    std::printf("test_voices: ok\n");
    return 0;
}
