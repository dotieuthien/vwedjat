#pragma once

// GET /openapi.json (OpenAPI 3) and GET /docs (Swagger UI).

#include "serve/api/openai_api.hpp"

#include <nlohmann/json.hpp>

#include <vector>

namespace vwedjat::serve {

// The API of these models; /metrics is listed when it is served.
nlohmann::json openapi_spec(const std::vector<ServedModel> & models, bool with_metrics);

// HTML page that loads Swagger UI and points it at /openapi.json
const char * swagger_page();

} // namespace vwedjat::serve
