// vwedjat bench: latency and throughput of a model, from the client's side and from the
// framework metrics (stage batches, model spans) over the measured rounds only.
//
//   ASR:  vwedjat bench --model M [--device D] [--streams N] [--rounds R] [--realtime] [ENGINE ARGS] AUDIO.wav
//   TTS:  vwedjat bench --model M [--device D] [--streams N] [--rounds R] [ENGINE ARGS] --text "..."
//   S2S:  vwedjat bench --model M [--device D] [--streams N] [--rounds R] [--realtime] [ENGINE ARGS] AUDIO.wav
//
// Every stream of a round gets the same input. Streams that share a batch can still
// give other outputs: a batch of another size rounds differently, which now and then
// moves a borderline word. The report counts them; tests/ checks that streams keep
// separate state.
//
// S2S streams are live conversations, fed one model step (the entry stage's chunk) at a
// time. Output frame k answers once input frame k + 1 is in: its latency is the time
// between the two, measured with --realtime (fed as fast as possible, it is queueing).

#include <vwedjat/vwedjat.hpp>

#include "serve/audio.hpp"
#include "serve/model_source.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace vwedjat {

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::duration d) {
    return std::chrono::duration<double>(d).count();
}

struct Options {
    serve::ModelSource source;
    std::string device, audio_path, text, trace_path, revision = "main", download_dir;
    int  n_streams = 1;
    int  rounds    = 3;
    bool realtime  = false;
    bool warmup    = true;
    TaskEngineArgs engine; // --asr.engine.*, --tts.engine.*, --s2s.engine.*
};

// One request as the client sees it.
struct Run {
    std::string       id, text, error;
    std::vector<float> pcm;
    Clock::time_point first_output, done, input_closed;
    bool              has_output = false;
    std::vector<Clock::time_point> sent; // S2S: each whole input frame appended
    std::vector<Clock::time_point> got;  // S2S: each output frame received
};

// Units of input per append: 160 ms of audio (ASR), one model step (S2S).
size_t input_piece(const Model & model, int sample_rate) {
    if (model.task() == Task::S2S) return size_t(model.pipeline_config().stages.front().params.chunk);
    return size_t(sample_rate) * 160 / 1000;
}

// Live conversations an S2S model runs at once: its stages' slots.
int conversation_slots(const PipelineConfig & config) {
    int slots = 0;
    for (const StageConfig & s : config.stages) slots = slots ? std::min(slots, s.params.max_slots) : s.params.max_slots;
    return slots;
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
}

std::string ms(double s) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f ms", 1000.0 * s);
    return buf;
}

std::string label(const metrics::Labels & labels, const std::string & key) {
    for (const auto & [k, v] : labels) if (k == key) return v;
    return "";
}

// One round: n_streams requests at once, fed in pieces (ASR, S2S) or whole (TTS).
std::vector<Run> run_round(Client & client, const Options & o, const std::vector<float> & audio, int sample_rate,
                           Clock::time_point & start) {
    const bool streamed = client.model().task() != Task::TTS;
    const bool s2s      = client.model().task() == Task::S2S;
    std::vector<Run> runs(static_cast<size_t>(o.n_streams));
    start = Clock::now();
    for (auto & r : runs) {
        if (streamed) {
            r.id = client.open_session();
        } else {
            OmniRequest req;
            req.inputs.text = o.text;
            r.id = client.submit(req);
            r.input_closed = Clock::now();
        }
    }
    std::vector<std::thread> readers;
    for (auto & r : runs) {
        readers.emplace_back([&client, &r, s2s] {
            for (;;) {
                const StreamItem item = client.recv(r.id);
                const auto now = Clock::now();
                if (!item.error.empty()) r.error = item.error;
                if (!r.has_output && !item.data.empty()) {
                    r.has_output   = true;
                    r.first_output = now;
                }
                if (s2s && !item.data.pcm.empty()) r.got.push_back(now);
                r.text += item.data.text;
                r.pcm.insert(r.pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
                if (item.done) break;
            }
            r.done = Clock::now();
        });
    }
    if (streamed) {
        const size_t piece = input_piece(client.model(), sample_rate);
        for (size_t i = 0, k = 0; i < audio.size(); i += piece, ++k) {
            if (o.realtime) { // a piece goes in once it has been spoken
                std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                          std::chrono::duration<double>(double(i) / sample_rate)));
            }
            StagePayload chunk;
            chunk.pcm.assign(audio.begin() + std::ptrdiff_t(i), audio.begin() + std::ptrdiff_t(std::min(audio.size(), i + piece)));
            for (auto & r : runs) {
                client.append_session(r.id, chunk);
                if (s2s && chunk.pcm.size() == piece) r.sent.push_back(Clock::now());
            }
        }
        if (o.realtime) { // the input ends when its audio does
            std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                      std::chrono::duration<double>(double(audio.size()) / sample_rate)));
        }
        const auto closed = Clock::now();
        for (auto & r : runs) {
            r.input_closed = closed;
            client.close_session(r.id);
        }
    }
    for (auto & t : readers) t.join();
    for (const auto & r : runs) {
        if (!r.error.empty()) throw std::runtime_error(r.error);
    }
    return runs;
}

} // namespace

int bench(int argc, char ** argv) {
    Options o;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model")              o.source.model = value();
        else if (a == "--load-format")   o.source.load_format = value();
        else if (a == "--revision")      o.revision = value();
        else if (a == "--download-dir")  o.download_dir = value();
        else if (a == "--device")        o.device = value();
        else if (a == "--streams")       o.n_streams = std::stoi(value());
        else if (a == "--rounds")        o.rounds = std::stoi(value());
        else if (a == "--realtime")      o.realtime = true;
        else if (a == "--no-warmup")     o.warmup = false;
        else if (a == "--text")          o.text = value();
        else if (a == "--trace")         o.trace_path = value();
        else if (is_engine_flag(a))      set_engine_arg(o.engine, a, value());
        else if (!a.empty() && a[0] == '-') throw std::invalid_argument("unknown option " + a);
        else if (o.audio_path.empty())   o.audio_path = a;
        else throw std::invalid_argument("more than one input file");
    }
    if (o.source.model.empty()) throw std::invalid_argument("bench needs --model");
    if (o.n_streams < 1 || o.rounds < 1) throw std::invalid_argument("--streams and --rounds must be at least 1");

    const auto t_load = Clock::now();
    LoadOptions lo;
    lo.device = o.device;
    const auto model = load_model(serve::resolve_model_path(o.source, o.revision, o.download_dir), lo);
    check_engine_args(o.engine, {model->task()});
    PipelineRunner runner(*model, o.engine);
    if (model->task() == Task::S2S && o.n_streams > conversation_slots(runner.config())) {
        throw std::invalid_argument(std::string(model->arch()) + " runs at most " + std::to_string(conversation_slots(runner.config())) +
                                    " conversations at once (its stages' slots); --streams " + std::to_string(o.n_streams) +
                                    " would make the others wait");
    }
    runner.start();
    Client client(runner);
    const double load_s = seconds(Clock::now() - t_load);
    const bool   asr    = model->task() == Task::ASR;
    const bool   s2s    = model->task() == Task::S2S;
    const int    sample_rate = int(model->sample_rate());

    std::vector<float> audio;
    if (asr || s2s) {
        if (o.audio_path.empty()) throw std::invalid_argument(std::string("an ") + to_string(model->task()) + " bench needs AUDIO.wav");
        std::ifstream file(o.audio_path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot open " + o.audio_path);
        std::stringstream bytes;
        bytes << file.rdbuf();
        Audio a = decode_wav(bytes.str());
        if (a.sample_rate != sample_rate) {
            throw std::runtime_error(o.audio_path + " is " + std::to_string(a.sample_rate) + " Hz, the model takes " +
                                     std::to_string(sample_rate) + " Hz");
        }
        audio = std::move(a.samples);
    } else if (o.text.empty()) {
        throw std::invalid_argument("a TTS bench needs --text");
    }

    std::printf("model   %s: %s\n", model->arch(), model->describe().c_str());
    std::printf("load    %.2f s\n", load_s);

    Clock::time_point start;
    if (o.warmup) { // first graphs, allocations, caches: not measured
        Options w = o;
        w.n_streams = 1;
        w.realtime  = false;
        run_round(client, w, audio, sample_rate, start);
    }
    if (!o.trace_path.empty()) trace::start(o.trace_path);
    const auto before = metrics::snapshot();

    std::vector<double> first, final_, e2e, round_s, frame_latency;
    double audio_in = 0.0, audio_out = 0.0;
    size_t frames_in = 0, frames_out = 0;
    size_t n_runs = 0, n_differ = 0; // streams whose output is not the first stream's of their round
    std::string text;
    for (int r = 0; r < o.rounds; ++r) {
        const auto runs = run_round(client, o, audio, sample_rate, start);
        double last = 0.0;
        for (const auto & x : runs) {
            if (x.has_output) first.push_back(seconds(x.first_output - start));
            final_.push_back(seconds(x.done - x.input_closed));
            e2e.push_back(seconds(x.done - start));
            last = std::max(last, seconds(x.done - start));
            audio_in  += double(audio.size()) / sample_rate;
            audio_out += double(x.pcm.size()) / sample_rate;
            frames_in  += x.sent.size();
            frames_out += x.got.size();
            for (size_t k = 0; k < x.got.size() && k + 1 < x.sent.size(); ++k) {
                frame_latency.push_back(seconds(x.got[k] - x.sent[k + 1]));
            }
            n_runs    += 1;
            n_differ  += x.text != runs[0].text || x.pcm.size() != runs[0].pcm.size();
        }
        round_s.push_back(last);
        text = runs[0].text;
    }
    const auto after = metrics::snapshot();
    if (!o.trace_path.empty()) trace::stop();

    double busy = 0.0;
    for (double s : round_s) busy += s;
    const double media = asr || s2s ? audio_in : audio_out; // seconds of audio handled
    char input[64];
    if (asr || s2s) std::snprintf(input, sizeof(input), "%.2f s of audio", double(audio.size()) / sample_rate);
    else     std::snprintf(input, sizeof(input), "%zu bytes of text", o.text.size());
    std::printf("input   %s, %d stream(s) x %d round(s), %s\n", input, o.n_streams, o.rounds,
                o.realtime ? "fed at real time" : "as fast as possible");
    if (!o.realtime) {
        std::printf("speed   RTF %.4f per stream (processing / audio), %.1fx real time in total\n",
                    percentile(round_s, 0.5) / (media / o.rounds / o.n_streams), media / busy);
    }
    std::printf("client  %-22s p50 %-10s p95 %-10s max %s\n", "first output", ms(percentile(first, .5)).c_str(),
                ms(percentile(first, .95)).c_str(), ms(percentile(first, 1)).c_str());
    if (s2s && o.realtime) {
        std::printf("        %-22s p50 %-10s p95 %-10s max %s\n", "frame latency", ms(percentile(frame_latency, .5)).c_str(),
                    ms(percentile(frame_latency, .95)).c_str(), ms(percentile(frame_latency, 1)).c_str());
    }
    std::printf("        %-22s p50 %-10s p95 %-10s max %s\n", asr || s2s ? "end of audio -> final" : "end of input -> final",
                ms(percentile(final_, .5)).c_str(), ms(percentile(final_, .95)).c_str(), ms(percentile(final_, 1)).c_str());
    std::printf("        %-22s p50 %-10s p95 %-10s max %s\n", "whole request", ms(percentile(e2e, .5)).c_str(),
                ms(percentile(e2e, .95)).c_str(), ms(percentile(e2e, 1)).c_str());

    // stage batches and model spans over the measured rounds
    std::map<std::string, const metrics::Sample *> base;
    for (const auto & s : before) base[s.name + label(s.labels, "stage") + label(s.labels, "span") + label(s.labels, "model")] = &s;
    for (const auto & s : after) {
        if (!s.is_histogram || label(s.labels, "model") != model->arch()) continue;
        const bool batch = s.name == "vwedjat_stage_batch_latency_seconds";
        const bool span  = s.name == "vwedjat_model_span_seconds";
        if (!batch && !span) continue;
        std::vector<uint64_t> c = s.counts;
        double sum = s.sum;
        auto it = base.find(s.name + label(s.labels, "stage") + label(s.labels, "span") + label(s.labels, "model"));
        if (it != base.end()) {
            for (size_t i = 0; i < c.size(); ++i) c[i] -= it->second->counts[i];
            sum -= it->second->sum;
        }
        uint64_t n = 0;
        for (uint64_t k : c) n += k;
        if (n == 0) continue;
        const std::string what = batch ? "stage " + label(s.labels, "stage") + " batch"
                                       : label(s.labels, "stage") + "/" + label(s.labels, "span");
        std::printf("%-7s %-22s n %-7llu mean %-10s p95~ %-10s total %.2f s (%.0f%% of wall)\n", batch ? "stage" : "span",
                    what.c_str(), (unsigned long long) n, ms(sum / double(n)).c_str(),
                    ms(metrics::quantile(s.bounds, c, 0.95)).c_str(), sum, 100.0 * sum / busy);
    }
    if (s2s) {
        std::printf("frames  %zu in, %zu out (one frame behind per stream)\n", frames_in / size_t(o.rounds),
                    frames_out / size_t(o.rounds));
    }
    if (n_differ > 0) {
        std::printf("differ  %zu of %zu streams gave another output than the first stream of their round\n", n_differ, n_runs);
    }
    if (asr || s2s) std::printf("text    %s\n", text.c_str());
    if (!o.trace_path.empty()) std::printf("trace   %s (open in https://ui.perfetto.dev)\n", o.trace_path.c_str());
    return 0;
}

} // namespace vwedjat
