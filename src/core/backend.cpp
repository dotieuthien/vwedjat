#include "core/backend.hpp"

#include <vwedjat/model.hpp>

#include <ggml-backend.h>

#include <stdexcept>

namespace vwedjat {

ggml_backend_dev_t find_device(const std::string & name) {
    if (ggml_backend_dev_count() == 0) {
        init_backends();
    }
    ggml_backend_dev_t dev = nullptr;
    if (name.empty()) {
        for (auto type : {GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU, GGML_BACKEND_DEVICE_TYPE_CPU}) {
            if ((dev = ggml_backend_dev_by_type(type))) break;
        }
    } else {
        dev = ggml_backend_dev_by_name(name.c_str());
    }
    if (!dev) {
        std::string names;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            names += std::string(names.empty() ? "" : ", ") + ggml_backend_dev_name(ggml_backend_dev_get(i));
        }
        throw std::runtime_error("no device " + (name.empty() ? std::string("available") : "named " + name) +
                                 " (devices: " + (names.empty() ? "none" : names) + ")");
    }
    return dev;
}

void init_backends() {
    ggml_backend_load_all();
}

std::vector<Device> list_devices() {
    std::vector<Device> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * type = "other";
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:   type = "cpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:   type = "gpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:  type = "igpu";  break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: type = "accel"; break;
            default: break;
        }
        devices.push_back({ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), type});
    }
    return devices;
}

} // namespace vwedjat
