// Voice cloning over HTTP: a recording in the request (ref_audio), and voices that clients
// upload (POST, GET, DELETE /v1/audio/voices), which outlive the server.

#include "speech_fixture.hpp"

#include "scheduling/speaker_cache.hpp"
#include "serve/audio.hpp"
#include "serve/sha256.hpp"
#include "serve/speaker_sample_store.hpp"
#include "serve/speech_service.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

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
    const SpeakerCacheKey a{"m", "a", "embedding"}, a2{"other", "a", "tokens"}, b{"m", "b", "embedding"}, c{"m", "c", "embedding"};
    cache.put(a, artifact(40));
    cache.put(b, artifact(40));
    CHECK(cache.get(a) && cache.get(a)->features.size() == 40 && !cache.get(a2) && !cache.get(c));
    cache.put(c, artifact(40)); // full: b was used least recently
    CHECK(cache.get(a) && !cache.get(b) && cache.get(c) && cache.bytes() == 80 * sizeof(float));
    cache.put(a, artifact(10)); // replaced
    CHECK(cache.bytes() == 50 * sizeof(float));
    cache.put(b, artifact(101));
    cache.put({"m", "", "embedding"}, artifact(1));
    CHECK(!cache.get(b) && !cache.get({"m", "", "embedding"}) && cache.get(c));

    cache.put(a2, artifact(10));
    cache.clear_voice("a"); // for every model
    CHECK(!cache.get(a) && !cache.get(a2) && cache.get(c));
    cache.put(a, artifact(10)); // from a request that was running
    CHECK(!cache.get(a) && cache.bytes() == 40 * sizeof(float));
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
    UploadedVoice voice;
    voice.name    = "Mai";
    voice.consent = "yes";
    voice.text    = "chào";
    service.upload_voice(voice, recording(2, 16000));

    auto body = CreateSpeechRequest::from_json(json({{"model", "cloner"}, {"input", "abc"}, {"voice", "mai"}}).dump());
    const auto built = service.build_generate_request(body);
    CHECK(built.model == &models[0] && built.request.inputs.text == "abc" && !built.request.params.count("voice"));
    CHECK(built.request.speaker && built.request.speaker->pcm.size() == size_t(2 * kRate) && built.request.speaker->text == "chào");

    body = CreateSpeechRequest::from_json(json({{"model", "cloner"}, {"input", "abc"}, {"voice", "lan"}}).dump());
    const auto own = service.build_generate_request(body);
    CHECK(!own.request.speaker && own.request.params.at("voice") == "lan");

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

int main() {
    test_speaker_cache();
    test_sha256();

    std::vector<ServedModel> models;
    SpeechSupport cloner;
    cloner.voices        = {"lan"};
    cloner.voice_cloning = true;
    models.push_back(serve_speller("cloner", cloner));
    models.push_back(serve_speller("plain", {}));
    SpeechSupport needy; // no voice of its own
    needy.parameters    = {"instructions"};
    needy.voice_cloning = true;
    needy.speech_reference_required = needy.speech_reference_text_required = needy.speech_reference_text_excludes_instructions = true;
    models.push_back(serve_speller("needy", needy));

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::temp_directory_path() / ("vwedjat_test_voices_" + std::to_string(stamp));
    test_speech_service(models, dir.string());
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
            CHECK(g_params.at("voice") == "lan"); // as the model spells it
        }

        // a name in use is never replaced
        refused(s.upload("Mai-01", recording(3, 16000)), 409, "voice_exists", "name");
        refused(s.upload("mai-01", recording(3, 16000)), 409, "voice_exists", "name");
        refused(s.upload("Lan", recording(3, 16000)), 409, "voice_exists", "name");
        for (const char * bad : {"../evil", "a/b", "a b", "a.b", "default", "\xc3\xa0"}) {
            refused(s.upload(bad, recording(3, 16000)), 400, "invalid_request", "name");
        }
        CHECK(!fs::exists(dir.parent_path() / "evil.wav"));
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
        const SpeakerCacheKey key{"speller", first_id, "embedding"};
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
    { // damaged voices are skipped, the others are there
        std::ofstream(dir / "voice-bad.json") << "{";
        std::ofstream(dir / "voice-lost.json")
            << json({{"name", "lost"}, {"ref_text", ""}, {"consent", "x"}, {"created_at", 1}, {"version", "1"}}).dump(); // no .wav
        const SpeakerSampleStore store(dir.string());
        CHECK(store.list().size() == 1 && store.list()[0].name == "Mai-01");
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
