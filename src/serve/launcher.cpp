// Full server lifecycle (sglang_omni/serve/launcher.py): load the models, start
// their pipelines, create the clients and the app, serve, stop on shutdown.

#include <vwedjat/serve.hpp>
#include <vwedjat/schedulers.hpp>

#include "serve/api/openai_api.hpp"
#include "serve/model_source.hpp"
#include "serve/speech/speech_service.hpp"

#include <httplib.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <exception>
#include <utility>

namespace vwedjat {

namespace {
httplib::Server * g_app = nullptr;
}

int launch_server(const ServerArgs & args) {
    std::vector<serve::ServedModel> models;
    std::unique_ptr<serve::SpeakerSampleStore> voices;
    try {
        if (args.models.empty()) {
            throw std::invalid_argument("no model given (--model)");
        }
        if (!args.voices_dir.empty()) {
            voices = std::make_unique<serve::SpeakerSampleStore>(args.voices_dir);
            std::printf("%zu uploaded voices in %s\n", voices->list().size(), args.voices_dir.c_str());
        }
        init_backends();
        for (const ServerModel & sm : args.models) {
            const std::string path =
                serve::resolve_model_path({sm.model, sm.load_format}, args.revision, args.download_dir);
            serve::ServedModel m;
            m.name = sm.served_model_name.empty() ? sm.model : sm.served_model_name;
            LoadOptions opts;
            opts.device = args.device;
            m.model  = load_model(path, opts);
            m.runner = std::make_unique<PipelineRunner>(*m.model, args.engine);
            m.runner->start();
            m.client = std::make_unique<Client>(*m.runner);
            m.admission = serve::Admission::create(args.max_running_requests, args.max_queued_requests);
            m.chunking = m.runner->config().audio_chunking;
            serve::validate_audio_chunking(m.chunking);
            serve::check_speech_support(m.name, m.model->speech_support());
            std::printf("loaded %s (%s) from %s: %s\n", m.name.c_str(), m.model->arch(), path.c_str(),
                        m.model->describe().c_str());
            int max_slots = 0;
            for (const StageConfig & s : m.runner->config().stages) {
                std::printf("  stage %s [%s]%s (%s)\n", s.name.c_str(), stage_scheduler(*m.model, s)->name(),
                            s.next.empty() ? "" : (" -> " + s.next).c_str(), describe_limits(s.params).c_str());
                max_slots = std::max(max_slots, s.params.max_slots);
            }
            if (max_slots > args.max_running_requests) {
                std::printf("  warning: a stage has %d slots, but --max-running-requests admits %d requests: "
                            "the other slots stay unused\n", max_slots, args.max_running_requests);
            }
            if (m.chunking.enabled) {
                std::printf("  long audio: chunks of up to %g s, %d at once; up to %s\n", m.chunking.max_audio_clip_s,
                            m.chunking.max_concurrent_chunks,
                            m.chunking.max_total_audio_s > 0
                                ? (std::to_string(int64_t(m.chunking.max_total_audio_s)) + " s").c_str() : "any length");
            }
            models.push_back(std::move(m));
        }
        std::vector<Task> tasks;
        for (const auto & m : models) tasks.push_back(m.model->task());
        check_engine_args(args.engine, tasks);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    // An open request holds an HTTP thread, also while it waits for admission: one thread
    // per running or queued request of every model, and a few for /health, /metrics and
    // the refusals past the queue.
    httplib::Server app;
    size_t n_threads = 8;
    for (const auto & m : models) n_threads += size_t(m.admission->max_running() + m.admission->max_queued());
    app.new_task_queue = [n_threads] { return new httplib::ThreadPool(n_threads); };
    app.set_logger([](const httplib::Request & req, const httplib::Response & res) {
        std::printf("%s %s -> %d\n", req.method.c_str(), req.path.c_str(), res.status);
        std::fflush(stdout);
    });
    serve::create_app(app, models, args.enable_metrics, std::move(voices));

    g_app = &app;
    std::signal(SIGINT,  [](int) { if (g_app) g_app->stop(); });
    std::signal(SIGTERM, [](int) { if (g_app) g_app->stop(); });

    if (!app.bind_to_port(args.host, args.port)) {
        std::fprintf(stderr, "error: cannot listen on %s:%d\n", args.host.c_str(), args.port);
        return 1;
    }
    std::printf("listening on http://%s:%d%s; per model up to %d requests running and %d queued\n", args.host.c_str(),
                args.port, args.enable_metrics ? " (metrics at /metrics)" : "", args.max_running_requests,
                args.max_queued_requests);
    const bool any = args.host == "0.0.0.0" || args.host == "::";
    std::printf("web UI at http://%s:%d/\n", any ? "localhost" : args.host.c_str(), args.port);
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
