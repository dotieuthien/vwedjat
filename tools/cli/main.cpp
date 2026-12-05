// vwedjat: command line (sglang_omni/cli/).
//
//   vwedjat serve -m MODEL [-m MODEL ...] [--device D] [--host H] [--port P] [--threads N]
//   vwedjat inspect MODEL
//   vwedjat devices

#include <vwedjat/vwedjat.hpp>

#ifdef VWEDJAT_HAS_SERVER
#include <vwedjat/serve.hpp>
#endif

#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace vwedjat;

static int usage(FILE * out, int code) {
    std::fprintf(out,
        "usage: vwedjat <command> [options]\n"
        "\n"
        "commands:\n"
        "  serve -m MODEL [-m MODEL ...]   OpenAI-compatible server\n"
        "        --device NAME              device for the weights, from `vwedjat devices`\n"
        "                                   (default: the first GPU, else the CPU)\n"
        "        --host HOST                address to listen on (default 127.0.0.1)\n"
        "        --port PORT                port (default 8080)\n"
        "        --threads N                HTTP threads = concurrent requests (default 16)\n"
        "  inspect MODEL                    model, hparams and pipeline of a checkpoint (no weights read)\n"
        "  devices                          ggml devices of this build\n"
        "\n"
        "MODEL is a .gguf file, a .safetensors file or a model folder with config.json.\n");
    return code;
}

static int devices() {
    init_backends();
    for (const auto & dev : list_devices()) {
        std::cout << dev.name << " (" << dev.type << "): " << dev.description << '\n';
    }
    return 0;
}

static int inspect(const std::string & path) {
    LoadOptions opts;
    opts.weights = false;
    const auto model = load_model(path, opts);
    std::cout << "arch:        " << model->arch() << '\n'
              << "task:        " << to_string(model->task()) << '\n'
              << "sample_rate: " << model->sample_rate() << '\n'
              << "details:     " << model->describe() << '\n'
              << "pipeline:\n";
    for (const auto & stage : model->pipeline_config().stages) {
        std::cout << "  " << stage.name << " [" << to_string(stage.scheduler) << "]"
                  << (stage.next.empty() ? "" : " -> " + stage.next) << '\n';
    }
    return 0;
}

#ifdef VWEDJAT_HAS_SERVER
static int serve(int argc, char ** argv) {
    ServerArgs args;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "-m" || a == "--model") args.model_paths.push_back(value());
        else if (a == "--device")        args.device = value();
        else if (a == "--host")          args.host = value();
        else if (a == "--port")          args.port = std::stoi(value());
        else if (a == "--threads")       args.n_threads = std::stoi(value());
        else throw std::invalid_argument("unknown option " + a);
    }
    return launch_server(args);
}
#endif

int main(int argc, char ** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    try {
        if (cmd == "devices" && argc == 2) return devices();
        if (cmd == "inspect" && argc == 3) return inspect(argv[2]);
#ifdef VWEDJAT_HAS_SERVER
        if (cmd == "serve") return serve(argc, argv);
#else
        if (cmd == "serve") {
            std::fprintf(stderr, "error: built without the server (VWEDJAT_BUILD_SERVER=OFF)\n");
            return 1;
        }
#endif
    } catch (const std::invalid_argument & e) {
        std::fprintf(stderr, "error: %s\n\n", e.what());
        return usage(stderr, 2);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (cmd == "-h" || cmd == "--help") return usage(stdout, 0);
    return usage(stderr, 2);
}
