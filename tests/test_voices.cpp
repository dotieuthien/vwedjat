// Voice cloning over HTTP: a recording in the request (ref_audio), and voices that clients
// upload (POST, GET, DELETE /v1/audio/voices), which outlive the server.

#include "speech_fixture.hpp"

#include "serve/audio.hpp"
#include "serve/voice_store.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <thread>

using nlohmann::json;
namespace fs = std::filesystem;

static std::string recording(double seconds, int rate) {
    return encode_wav(std::vector<float>(size_t(seconds * rate), 0.25f), rate);
}
static std::string data_url(const std::string & wav) { return "data:audio/wav;base64," + encode_base64(wav); }

// a server over `models`, with or without a folder for voices
struct TestServer {
    std::optional<VoiceStore> store;
    httplib::Server           app;
    std::thread               thread;
    int                       port = 0;

    TestServer(std::vector<ServedModel> & models, const std::string & dir) {
        if (!dir.empty()) store.emplace(dir);
        create_app(app, models, false, store ? &*store : nullptr);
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

int main() {
    std::vector<ServedModel> models;
    SpeechSupport cloner;
    cloner.voices        = {"lan"};
    cloner.voice_cloning = true;
    models.push_back(serve_speller("cloner", cloner));
    models.push_back(serve_speller("plain", {}));

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::temp_directory_path() / ("vwedjat_test_voices_" + std::to_string(stamp));
    std::string first_id;
    {
        const TestServer s(models, dir.string());

        // a recording in the request, at the model's rate when it gets there
        CHECK(s.speak({{"input", "a"}, {"ref_audio", data_url(recording(4, 16000))}, {"ref_text", "xin chào"}})->status == 200);
        SpeakerReference got = speaker();
        CHECK(got.pcm.size() == size_t(4 * kRate) && std::fabs(got.pcm[size_t(2 * kRate)] - 0.25f) < 1e-3f);
        CHECK(got.text == "xin chào" && got.id.empty());
        CHECK(s.speak({{"input", "a"}})->status == 200);
        CHECK(speaker().pcm.empty()); // the next request has none

        const std::string good = data_url(recording(4, 16000));
        refused(s.speak({{"model", "plain"}, {"input", "a"}, {"ref_audio", good}}), 400, "unsupported_parameter", "ref_audio");
        refused(s.speak({{"input", "a"}, {"ref_audio", good}, {"voice", "lan"}}), 400, "invalid_request", "voice");
        refused(s.speak({{"input", "a"}, {"ref_text", "xin chào"}}), 400, "invalid_request", "ref_text");
        for (const std::string & bad : {std::string("https://example.com/a.wav"), std::string("file:///etc/passwd"), std::string("/etc/passwd"),
                                        std::string("data:audio/wav;base64,***"), data_url("not a wav"), data_url(recording(2.9, 16000)),
                                        data_url(recording(30.1, 16000)), data_url(recording(4, 4000))}) {
            refused(s.speak({{"input", "a"}, {"ref_audio", bad}}), 400, "invalid_audio", "ref_audio");
        }

        // upload, list, use
        const auto r = s.upload("Mai-01", recording(3, 48000), {{"ref_text", "chào bạn", "", ""}});
        CHECK(r && r->status == 200);
        const json voice = json::parse(r->body);
        CHECK(voice.at("object") == "audio.voice" && voice.at("id") == "Mai-01" && voice.at("type") == "audio_sample");
        CHECK(voice.at("created_at").get<int64_t>() > 0);
        CHECK(s.voices("cloner").at("uploaded_voices") == json({"Mai-01"}) && s.voices("cloner").at("voices") == json({"lan"}));
        CHECK(s.voices("plain").at("uploaded_voices").empty()); // it cannot speak with it
        CHECK(s.speak({{"input", "a"}, {"voice", "Mai-01"}})->status == 200);
        got = speaker();
        CHECK(got.pcm.size() == size_t(3 * kRate) && got.text == "chào bạn" && !got.id.empty());
        first_id = got.id;
        CHECK(s.speak({{"input", "a"}, {"voice", {{"id", "Mai-01"}}}})->status == 200);
        CHECK(speaker().id == first_id); // the same voice, for a model that keeps what it computed
        refused(s.speak({{"model", "plain"}, {"input", "a"}, {"voice", "Mai-01"}}), 400, "voice_not_found", "voice");
        refused(s.speak({{"input", "a"}, {"voice", "mai-01"}}), 400, "voice_not_found", "voice");

        // a name in use is never replaced
        refused(s.upload("Mai-01", recording(3, 16000)), 409, "voice_exists", "name");
        refused(s.upload("mai-01", recording(3, 16000)), 409, "voice_exists", "name");
        refused(s.upload("lan", recording(3, 16000)), 409, "voice_exists", "name");
        for (const char * bad : {"../evil", "a/b", "a b", "a.b", "default", "\xc3\xa0"}) {
            refused(s.upload(bad, recording(3, 16000)), 400, "invalid_request", "name");
        }
        CHECK(!fs::exists(dir.parent_path() / "evil.wav"));
        refused(s.upload("short", recording(1, 16000)), 400, "invalid_audio", "audio_sample");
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
        const auto r = s.remove("Mai-01");
        CHECK(r && r->status == 200);
        CHECK(json::parse(r->body) == json({{"id", "Mai-01"}, {"object", "audio.voice.deleted"}, {"deleted", true}}));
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
    { // a folder that is not as the store left it stops the server, with the file at fault
        std::ofstream(dir / "voice-bad.json") << "{";
        std::string why;
        try {
            VoiceStore broken(dir.string());
        } catch (const std::runtime_error & e) {
            why = e.what();
        }
        CHECK(why.find("voice-bad.json") != std::string::npos);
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
