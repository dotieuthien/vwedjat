// Full server lifecycle (sglang_omni/serve/launcher.py): load the models, start
// their pipelines, create the clients and the app, serve, stop on shutdown.

#include <vwedjat/serve.hpp>

#include "serve/openai_api.hpp"

#include <httplib.h>

#include <csignal>
#include <cstdio>
#include <exception>

namespace vwedjat {

namespace {
httplib::Server * g_app = nullptr;
}

int launch_server(const ServerArgs & args) {
    std::vector<serve::ServedModel> models;
    try {
        if (args.model_paths.empty()) {
            throw std::invalid_argument("no model given (-m)");
        }
        init_backends();
        for (const std::string & path : args.model_paths) {
            serve::ServedModel m;
            LoadOptions opts;
            opts.device = args.device;
            m.model  = load_model(path, opts);
            m.runner = std::make_unique<PipelineRunner>(*m.model);
            m.runner->start();
            m.client = std::make_unique<Client>(*m.runner);
            std::printf("loaded %s from %s: %s\n", m.model->arch(), path.c_str(), m.model->describe().c_str());
            for (const StageConfig & s : m.runner->config().stages) {
                std::printf("  stage %s [%s]%s\n", s.name.c_str(), to_string(s.scheduler),
                            s.next.empty() ? "" : (" -> " + s.next).c_str());
            }
            models.push_back(std::move(m));
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    httplib::Server app;
    const size_t n_threads = size_t(args.n_threads > 0 ? args.n_threads : 1);
    app.new_task_queue = [n_threads] { return new httplib::ThreadPool(n_threads); };
    app.set_logger([](const httplib::Request & req, const httplib::Response & res) {
        std::printf("%s %s -> %d\n", req.method.c_str(), req.path.c_str(), res.status);
        std::fflush(stdout);
    });
    serve::create_app(app, models);

    g_app = &app;
    std::signal(SIGINT,  [](int) { if (g_app) g_app->stop(); });
    std::signal(SIGTERM, [](int) { if (g_app) g_app->stop(); });

    if (!app.bind_to_port(args.host, args.port)) {
        std::fprintf(stderr, "error: cannot listen on %s:%d\n", args.host.c_str(), args.port);
        return 1;
    }
    std::printf("listening on http://%s:%d\n", args.host.c_str(), args.port);
    std::fflush(stdout);
    app.listen_after_bind();
    g_app = nullptr;

    // clients first, then pipelines (their threads), then models
    for (auto & m : models) {
        m.client.reset();
        m.runner->stop();
    }
    return 0;
}

} // namespace vwedjat
