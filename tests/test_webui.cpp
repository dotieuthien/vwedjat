// GET /: the embedded web UI page, served by create_app.

#include "serve/openai_api.hpp"
#include "serve/webui.hpp"

#include <httplib.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::serve;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// GET `path` from a server built by create_app on a free local port
static httplib::Result get(const std::string & path) {
    std::vector<ServedModel> none;
    httplib::Server app;
    create_app(app, none);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);
    httplib::Result res = cli.Get(path);
    app.stop();
    server.join();
    return res;
}

int main() {
    const std::string page(webui_page());
    CHECK(page.rfind("<!doctype html>", 0) == 0);
    CHECK(page.find("<title>vwedjat</title>") != std::string::npos);
    CHECK(page.find("/v1/audio/transcriptions") != std::string::npos);
    CHECK(page.find("/v1/audio/speech") != std::string::npos);
    CHECK(page.find("\"/v1/realtime\"") != std::string::npos);
    CHECK(page.find("data-mode=\"s2s\"") != std::string::npos);            // the conversation tab
    CHECK(page.find("response.output_audio.delta") != std::string::npos);   // plays the assistant's audio
    CHECK(page.find("talkSchedule(T, out.currentTime") != std::string::npos); // and keeps its delay bounded
    CHECK(page.find("://") == std::string::npos); // nothing from the internet: works offline

    const auto on = get("/");
    CHECK(on && on->status == 200);
    CHECK(on->get_header_value("Content-Type").rfind("text/html", 0) == 0);
    CHECK(on->body == page);

    std::printf("test_webui: ok (%zu bytes)\n", page.size());
    return 0;
}
