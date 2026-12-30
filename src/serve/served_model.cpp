#include "serve/served_model.hpp"

namespace vwedjat::serve {

ServedModel * pick_model(std::vector<ServedModel> & models, bool ModelCapabilities::*capability, const std::string & name) {
    ServedModel * first = nullptr;
    for (auto & m : models) {
        if (!(m.model->capabilities().*capability)) continue;
        if (name == m.name || name == m.model->arch()) return &m;
        if (!first) first = &m;
    }
    return first;
}

} // namespace vwedjat::serve
