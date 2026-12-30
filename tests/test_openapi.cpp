// GET /openapi.json and /docs: the OpenAPI description lists every route of the
// server, and the Swagger UI page loads pinned, hash-checked assets.

#include "serve/api/openapi.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace vwedjat;
using namespace vwedjat::serve;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

int main() {
    std::vector<ServedModel> none;
    const auto spec = openapi_spec(none, /*with_metrics =*/ true);
    CHECK(spec["openapi"] == "3.0.3");
    for (const char * path : {"/v1/audio/transcriptions", "/v1/realtime", "/v1/audio/speech", "/v1/audio/voices", "/v1/audio/voices/{id}", "/v1/models", "/model_info", "/health", "/metrics"}) {
        CHECK(spec["paths"].contains(path));
    }
    const auto & form = spec["paths"]["/v1/audio/transcriptions"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"];
    CHECK(form["required"][0] == "file");
    CHECK(form["properties"]["file"]["format"] == "binary");
    CHECK(form["properties"]["model"]["example"] == "whisper-1"); // no ASR model served
    CHECK(spec["paths"]["/v1/audio/transcriptions"]["post"]["responses"].contains("400"));
    CHECK(spec["paths"]["/v1/realtime"]["get"]["responses"].contains("101")); // a WebSocket upgrade
    for (const char * path : {"/v1/realtime", "/v1/audio/voices"}) { // a list, as OpenAPI has it
        const auto & parameters = spec["paths"][path]["get"]["parameters"];
        CHECK(parameters.is_array() && parameters.size() == 1 && parameters[0]["name"] == "model");
    }
    CHECK(spec["paths"]["/v1/audio/voices"]["post"]["requestBody"]["content"].contains("multipart/form-data"));
    const auto & id = spec["paths"]["/v1/audio/voices/{id}"]["delete"]["parameters"];
    CHECK(id.is_array() && id.size() == 1 && id[0]["in"] == "path");
    CHECK(spec["components"]["schemas"].contains("Error"));
    CHECK(!openapi_spec(none, /*with_metrics =*/ false)["paths"].contains("/metrics"));

    const std::string page = swagger_page();
    CHECK(page.find("url: \"/openapi.json\"") != std::string::npos);
    CHECK(page.find("swagger-ui-dist@5.17.14/swagger-ui-bundle.js") != std::string::npos);
    CHECK(page.find("integrity=\"sha384-") != std::string::npos);
    std::printf("test_openapi: ok\n");
    return 0;
}
