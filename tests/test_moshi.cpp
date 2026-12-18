// Moshi (moshi-s2s-streaming). Without a checkpoint: the delays between the LM's token
// streams and the text of its tokens. With one, each stage and the whole pipeline
// against moshi-ggml run on the same weights and audio:
//
//   VWEDJAT_TEST_MOSHI=<GGUF from tools/convert/moshi_to_gguf.py>
//   VWEDJAT_TEST_MOSHI_REF=<folder>, made with moshi-ggml from GGUFs of the same weights
//   (LM.gguf from its export_gguf.py, MIMI.gguf from its export_mimi_gguf.py):
//     input.f32       mono 24 kHz float32 PCM, whole 1920-sample frames
//     user_codes.txt  moshi-ggml --encode MIMI.gguf < input.f32
//     lm_codes.txt    moshi-ggml LM.gguf < user_codes.txt
//     out.f32         moshi-ggml --audio LM.gguf MIMI.gguf TOKENIZER.model < input.f32 2> /dev/null
//     text.txt        cut -d' ' -f1 lm_codes.txt | moshi-ggml --text TOKENIZER.model
//                     (--audio prints the same text to stderr, mixed with ggml's logs)
//   VWEDJAT_TEST_DEVICE=<device, e.g. CPU>   (default: the first GPU, else the CPU)
//
// On the CPU, codes and text tokens must match exactly and PCM within kPcmTolerance. On
// a GPU, codes and tokens are only reported, and the decoder's PCM is held to
// kGpuPcmTolerance. On both, the pipeline must give what the stages give one after another.

#include <vwedjat/vwedjat.hpp>

#include "core/backend.hpp"
#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vwedjat;
using moshi_s2s_streaming::FrameAligner;
using moshi_s2s_streaming::Vocab;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

using Tokens = std::vector<int32_t>;

// moshi-ggml (CPU only) and vwedjat run the same ggml ops in the same order
constexpr float kPcmTolerance = 1e-5f;
// Mimi's decoder on a GPU against moshi-ggml on the CPU, from the same tokens
// (6.5e-4 on an RTX 3090)
constexpr float kGpuPcmTolerance = 5e-3f;

constexpr int32_t kTextInit = 32000, kAudioInit = 2048;

static Tokens concat(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens & p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// U[t]: the user's codes of frame t; G[t]: the LM's raw output at step t
static Tokens user_codes(int t) {
    Tokens u;
    for (int k = 0; k < 8; ++k) u.push_back(100 * t + k);
    return u;
}
static Tokens generated(int t) {
    Tokens g{1000 + t};
    for (int k = 0; k < 8; ++k) g.push_back(10 * t + k);
    return g;
}

static void test_frame_aligner() {
    FrameAligner a(8, kTextInit, kAudioInit);
    const Tokens init7(7, kAudioInit);

    // step 0 reads initial tokens only and outputs nothing
    CHECK(a.input(user_codes(0)) == concat({{kTextInit}, Tokens(16, kAudioInit)}));
    CHECK(a.commit(generated(0)).empty());
    CHECK(a.position() == 1);

    // step 1: text and codebook 0 of G[0] and U[1]; codebooks 1.. still initial
    const Tokens g0 = generated(0), g1 = generated(1), g2 = generated(2);
    const Tokens u1 = user_codes(1), u2 = user_codes(2);
    CHECK(a.input(u1) == concat({{g0[0], g0[1]}, init7, {u1[0]}, init7}));
    // output frame 0: text and codebook 0 from G[0], codebooks 1.. from G[1]
    CHECK(a.commit(g1) == concat({{g0[0], g0[1]}, Tokens(g1.begin() + 2, g1.end())}));

    // step 2: every codebook of the raw G[1] (not the aligned frame), U[2][0], U[1][1..]
    CHECK(a.input(u2) == concat({g1, {u2[0]}, Tokens(u1.begin() + 1, u1.end())}));
    CHECK(a.commit(g2) == concat({{g1[0], g1[1]}, Tokens(g2.begin() + 2, g2.end())}));

    // N frames give N - 1 output frames, none holding an initial token
    a.reset();
    CHECK(a.position() == 0);
    int outputs = 0;
    for (int t = 0; t < 10; ++t) {
        a.input(user_codes(t));
        const Tokens out = a.commit(generated(t));
        if (out.empty()) continue;
        ++outputs;
        CHECK(out.size() == 9);
        CHECK(out[0] != kTextInit);
        for (size_t k = 1; k < out.size(); ++k) CHECK(out[k] != kAudioInit);
    }
    CHECK(outputs == 9);

    // reset starts over from initial tokens
    a.reset();
    CHECK(a.input(user_codes(5)) == concat({{kTextInit}, Tokens(16, kAudioInit)}));

    bool threw = false;
    try { a.input(Tokens(7, 0)); } catch (const std::logic_error &) { threw = true; }
    CHECK(threw);
}

static void test_vocab() {
    const Vocab v({"<unk>", "\xe2\x96\x81hello", "\xe2\x96\x81wor\xe2\x96\x81ld", "<pad>", "!"});
    CHECK(v.piece(0).empty() && v.piece(3).empty()); // padding
    CHECK(v.piece(1) == " hello");
    CHECK(v.piece(2) == " wor ld");
    CHECK(v.piece(4) == "!");
    for (int32_t bad : {-1, 5}) {
        bool threw = false;
        try { v.piece(bad); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
    }
}

//
// with a checkpoint
//

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static std::vector<float> read_f32(const std::string & path) {
    const std::string bytes = read_file(path);
    std::vector<float> out(bytes.size() / sizeof(float));
    std::copy(bytes.begin(), bytes.begin() + std::ptrdiff_t(out.size() * sizeof(float)), reinterpret_cast<char *>(out.data()));
    return out;
}

static std::vector<Tokens> read_rows(const std::string & path) {
    std::istringstream in(read_file(path));
    std::vector<Tokens> rows;
    for (std::string line; std::getline(in, line);) {
        std::istringstream row(line);
        Tokens t;
        for (int32_t v; row >> v;) t.push_back(v);
        rows.push_back(t);
    }
    return rows;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// Prints how many frames agree, so a run on another backend shows how far it drifts.
static bool same_rows(const char * what, const std::vector<Tokens> & got, const std::vector<Tokens> & want) {
    CHECK(got.size() == want.size());
    size_t equal = 0, first = got.size();
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] == want[i]) ++equal;
        else if (first == got.size()) first = i;
    }
    std::printf("%s: %zu/%zu frames equal", what, equal, got.size());
    if (first < got.size()) std::printf(", the first difference at frame %zu", first);
    std::printf("\n");
    return equal == got.size();
}

static std::vector<StagePayload> token_chunks(const std::vector<Tokens> & rows) {
    std::vector<StagePayload> out(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) out[i].tokens = rows[i];
    return out;
}

// Runs one stage's model runner over `chunks`, one item of one stream per batch.
static std::vector<StagePayload> run_stage(const Model & model, const std::string & name, const std::vector<StagePayload> & chunks) {
    for (const StageConfig & stage : model.pipeline_config().stages) {
        if (stage.name != name) continue;
        const auto runner = model.create_model_runner(stage);
        std::vector<StagePayload> out;
        int64_t pos = 0;
        for (const StagePayload & chunk : chunks) {
            ScheduleBatch batch;
            batch.items.push_back({7, 0, Phase::Prefill, pos, chunk.n_units()});
            pos += chunk.n_units();
            const auto result = runner->run_batch(batch, {chunk});
            CHECK(result.size() == 1 && result[0].id == 7 && !result[0].finished);
            out.push_back(result[0].data);
        }
        return out;
    }
    throw std::runtime_error("no stage " + name);
}

struct Speech {
    std::vector<float> pcm;
    std::string        text;
};

// Streams `pcm` into a session in pieces that do not line up with frames.
static void append(Client & client, const std::string & id, const std::vector<float> & pcm, size_t piece = 1000) {
    for (size_t i = 0; i < pcm.size(); i += piece) {
        StagePayload chunk;
        chunk.pcm.assign(pcm.begin() + std::ptrdiff_t(i), pcm.begin() + std::ptrdiff_t(std::min(pcm.size(), i + piece)));
        client.append_session(id, chunk);
    }
}

static Speech receive(Client & client, const std::string & id) {
    Speech out;
    for (;;) {
        const StreamItem item = client.recv(id);
        if (!item.error.empty()) {
            std::fprintf(stderr, "error: %s\n", item.error.c_str());
            CHECK(false);
        }
        out.pcm.insert(out.pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
        out.text += item.data.text;
        if (item.done) return out;
    }
}

// Runs the three stages one after another, each on the previous one's output.
static Speech run_chain(const Model & model, const std::vector<StagePayload> & pcm_chunks) {
    const auto codes   = run_stage(model, "mimi_encoder", pcm_chunks);
    const auto aligned = run_stage(model, "lm", codes);
    CHECK(aligned[0].empty());
    Speech out;
    for (const StagePayload & s : run_stage(model, "mimi_decoder", std::vector<StagePayload>(aligned.begin() + 1, aligned.end()))) {
        out.pcm.insert(out.pcm.end(), s.pcm.begin(), s.pcm.end());
        out.text += s.text;
    }
    return out;
}

static void test_checkpoint(const std::string & path, const std::string & ref) {
    LoadOptions opts;
    const char * dev_name = std::getenv("VWEDJAT_TEST_DEVICE");
    if (dev_name) opts.device = dev_name;
    const bool on_cpu = ggml_backend_dev_type(find_device(dev_name ? dev_name : "")) == GGML_BACKEND_DEVICE_TYPE_CPU;
    const auto model = load_model(path, opts);
    CHECK(std::string(model->arch()) == "moshi-s2s-streaming");
    std::printf("%s\n", model->describe().c_str());

    const std::vector<float> input = read_f32(ref + "/input.f32");
    const std::vector<Tokens> user = read_rows(ref + "/user_codes.txt"), lm = read_rows(ref + "/lm_codes.txt");
    const std::vector<float> out_ref = read_f32(ref + "/out.f32");
    const std::string text_ref = read_file(ref + "/text.txt");
    const size_t frames = input.size() / 1920;
    CHECK(frames >= 2 && input.size() == frames * 1920);
    CHECK(user.size() == frames && lm.size() == frames - 1);

    // Each stage reads the reference's input, so a difference in one stage does not
    // hide how the next one does.
    bool same = true;

    // mimi_encoder: one frame -> the user's 8 codes
    std::vector<StagePayload> chunks(frames);
    for (size_t f = 0; f < frames; ++f) chunks[f].pcm.assign(input.begin() + std::ptrdiff_t(f * 1920), input.begin() + std::ptrdiff_t((f + 1) * 1920));
    std::vector<Tokens> codes;
    for (const StagePayload & c : run_stage(*model, "mimi_encoder", chunks)) codes.push_back(c.tokens);
    same &= same_rows("mimi_encoder codes", codes, user);

    // lm: nothing at the first frame, then each aligned frame
    const auto aligned = run_stage(*model, "lm", token_chunks(user));
    CHECK(aligned[0].empty());
    std::vector<Tokens> lm_out;
    for (size_t f = 1; f < frames; ++f) lm_out.push_back(aligned[f].tokens);
    same &= same_rows("lm tokens", lm_out, lm);

    // mimi_decoder: aligned frame -> PCM and text
    const auto speech = run_stage(*model, "mimi_decoder", token_chunks(lm));
    Speech direct;
    for (const StagePayload & s : speech) {
        CHECK(s.pcm.size() == 1920);
        direct.pcm.insert(direct.pcm.end(), s.pcm.begin(), s.pcm.end());
        direct.text += s.text;
    }
    const float diff = max_abs_diff(direct.pcm, out_ref);
    std::printf("mimi_decoder PCM: max |vwedjat - moshi-ggml| = %g over %zu samples\n", double(diff), direct.pcm.size());
    CHECK(direct.text == text_ref);

    Speech chained;
    if (on_cpu) {
        CHECK(same && diff <= kPcmTolerance);
        chained = direct; // every stage gave the reference's output for the reference's input
    } else {
        // A GPU's kernels round differently (its Q8_0 matmuls quantize the activations
        // their own way), which flips a code wherever two are nearly tied: in Mimi's
        // quantizer, and in the LM, which reads its own tokens back, so every frame after
        // a flip differs. Only the decoder, which has no feedback, is held to a tolerance.
        CHECK(diff <= kGpuPcmTolerance);
        chained = run_chain(*model, chunks);
    }

    // The pipeline: the same, from audio streamed in pieces that do not line up with
    // frames; a tail shorter than a frame is dropped.
    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);
    {
        const std::string id = client.open_session();
        std::vector<float> with_tail = input;
        with_tail.resize(input.size() + 700, 0.25f);
        append(client, id, with_tail);
        client.close_session(id);
        const Speech s = receive(client, id);
        CHECK(s.pcm == chained.pcm);
        CHECK(s.text == chained.text);
    }
    // Two streams at once, the second different, keep their state apart; a third
    // stream then takes a slot one of them used and starts from scratch.
    {
        std::vector<float> other(input.rbegin(), input.rend());
        const std::string a = client.open_session(), b = client.open_session();
        for (size_t i = 0; i < input.size(); i += 1500) {
            const size_t end = std::min(input.size(), i + 1500);
            StagePayload pa, pb;
            pa.pcm.assign(input.begin() + std::ptrdiff_t(i), input.begin() + std::ptrdiff_t(end));
            pb.pcm.assign(other.begin() + std::ptrdiff_t(i), other.begin() + std::ptrdiff_t(end));
            client.append_session(a, pa);
            client.append_session(b, pb);
        }
        client.close_session(a);
        client.close_session(b);
        const Speech sa = receive(client, a);
        const Speech sb = receive(client, b);
        CHECK(sa.pcm == chained.pcm && sa.text == chained.text);
        CHECK(sb.pcm.size() == chained.pcm.size() && sb.pcm != chained.pcm); // B is another stream

        const std::string c = client.open_session();
        append(client, c, input, 1920);
        client.close_session(c);
        const Speech sc = receive(client, c);
        CHECK(sc.pcm == chained.pcm && sc.text == chained.text);
    }
    runner.stop();
}

int main() {
    test_frame_aligner();
    test_vocab();

    const char * path = std::getenv("VWEDJAT_TEST_MOSHI");
    const char * ref  = std::getenv("VWEDJAT_TEST_MOSHI_REF");
    if (!path || !ref) {
        std::printf("checkpoint test skipped (set VWEDJAT_TEST_MOSHI and VWEDJAT_TEST_MOSHI_REF)\n");
        return 0;
    }
    init_backends();
    try {
        test_checkpoint(path, ref);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
