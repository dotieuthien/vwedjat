#include <vwedjat/vwedjat.hpp>

#include <exception>
#include <iostream>
#include <string>

static int usage(std::ostream & out, int code) {
    out << "usage: vwedjat-cli devices\n"
           "       vwedjat-cli inspect <model.gguf | model.safetensors | model_dir>\n";
    return code;
}

int main(int argc, char ** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";

    try {
        if (cmd == "devices" && argc == 2) {
            vwedjat::init_backends();
            for (const auto & dev : vwedjat::list_devices()) {
                std::cout << dev.name << " (" << dev.type << "): " << dev.description << '\n';
            }
            return 0;
        }

        if (cmd == "inspect" && argc == 3) {
            const auto model = vwedjat::load_model(argv[2]);
            std::cout << "arch:        " << model->arch() << '\n'
                      << "task:        " << (model->task() == vwedjat::Task::ASR ? "asr" : "tts") << '\n'
                      << "sample_rate: " << model->sample_rate() << '\n'
                      << "details:     " << model->describe() << '\n'
                      << "pipeline:\n";
            for (const auto & stage : model->pipeline().stages) {
                std::cout << "  " << stage.name << " [" << vwedjat::to_string(stage.scheduler) << "]"
                          << (stage.next.empty() ? "" : " -> " + stage.next) << '\n';
            }
            return 0;
        }
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    if (cmd == "-h" || cmd == "--help") {
        return usage(std::cout, 0);
    }
    return usage(std::cerr, 2);
}
