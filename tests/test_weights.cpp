// ModelLoader weights: tiny GGUF and safetensors checkpoints written here, loaded on the CPU.
// With VWEDJAT_TEST_NEMOTRON=<path to the official .gguf>, also loads every
// Nemotron weight from it.

#include <vwedjat/model.hpp>

#include "core/backend.hpp"
#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace vwedjat;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// `fn` throws an exception whose message contains `needle`
static void check_throws(const char * line, const std::string & needle, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        if (std::string(e.what()).find(needle) != std::string::npos) return;
        std::fprintf(stderr, "%s: threw \"%s\", expected it to mention \"%s\"\n", line, e.what(), needle.c_str());
        std::exit(1);
    }
    std::fprintf(stderr, "%s: did not throw (expected \"%s\")\n", line, needle.c_str());
    std::exit(1);
}
#define STR2(x) #x
#define STR(x) STR2(x)
#define CHECK_THROWS(needle, ...) check_throws(__FILE__ ":" STR(__LINE__), needle, [&] { __VA_ARGS__; })

static std::vector<float> to_floats(const ggml_tensor * t) {
    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> out(size_t(ggml_nelements(t)));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else {
        ggml_get_type_traits(t->type)->to_float(raw.data(), out.data(), int64_t(out.size()));
    }
    return out;
}

//
// fixtures
//

// a.f32 {3, 2} = 0..5, b.f16 {4} = 0.5 * i, c.q8_0 {32, 2} = sin(i), extra.x {2}
static std::string write_gguf(const fs::path & dir) {
    ggml_init_params params = {16 << 20, nullptr, false};
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    for (int i = 0; i < 6; ++i) ((float *) a->data)[i] = float(i);
    ggml_set_name(a, "a.f32");

    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4);
    for (int i = 0; i < 4; ++i) ((ggml_fp16_t *) b->data)[i] = ggml_fp32_to_fp16(0.5f * float(i));
    ggml_set_name(b, "b.f16");

    std::vector<float> src(64);
    for (int i = 0; i < 64; ++i) src[size_t(i)] = std::sin(float(i));
    ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, 2);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), c->data, 0, 2, 32, nullptr);
    ggml_set_name(c, "c.q8_0");

    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    ((float *) x->data)[0] = ((float *) x->data)[1] = 0.0f;
    ggml_set_name(x, "extra.x");

    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "test");
    const char * map[] = {"en-US:0", "en:0", "auto:101"}; // GGUF's stand-in for a string -> int map
    gguf_set_arr_str(g, "test.map", map, 3);
    const char * bad[] = {"en"};
    gguf_set_arr_str(g, "test.bad_map", bad, 1);
    const int32_t durations[] = {0, 1, 2, -4};
    gguf_set_arr_data(g, "test.durations", GGUF_TYPE_INT32, durations, 4);
    for (ggml_tensor * t : {a, b, c, x}) gguf_add_tensor(g, t);
    const std::string path = (dir / "weights.gguf").string();
    CHECK(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// PyTorch-order tensors: w F32 [2, 3] = 0..5, h BF16 [2] = {1.5, -2}, step I64 [1]
static std::string write_safetensors(const fs::path & dir) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << "{}";
    std::string data;
    for (int i = 0; i < 6; ++i) { float f = float(i); data.append(reinterpret_cast<char *>(&f), 4); }
    for (float f : {1.5f, -2.0f}) { // bf16 = the high half of the f32
        uint32_t u; std::memcpy(&u, &f, 4);
        const uint16_t h = uint16_t(u >> 16);
        data.append(reinterpret_cast<const char *>(&h), 2);
    }
    const int64_t step = 7;
    data.append(reinterpret_cast<const char *>(&step), 8);
    const std::string header = R"({"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
                               R"("h":{"dtype":"BF16","shape":[2],"data_offsets":[24,28]},)"
                               R"("step":{"dtype":"I64","shape":[1],"data_offsets":[28,36]}})";
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header << data;
    return dir.string();
}

// A checkpoint whose names, shapes and configs differ from what the model declares:
// q_proj.weight F32 [2, 3] = 0..5, conv.pw F32 [2, 3, 1] = 0..5 (a trailing 1, as a
// PyTorch conv1d kernel), lstm.weight_ih_l0 F32 [2] = {7, 8}; config.json with a vocab
// object and a language map, processor_config.json with a nested value.
static std::string write_hf_style(const fs::path & dir) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << R"({"vocab": {"b": 1, "a": 0, "c": 2}, "langs": {"en": 0, "en-US": 0, "auto": 5},
                                             "bad_vocab": {"a": 0, "b": 0}, "durations": [0, 1, 2, 4]})";
    std::ofstream(dir / "processor_config.json") << R"({"feature_extractor": {"n_fft": 512}})";
    std::string data;
    for (int k = 0; k < 2; ++k) {
        for (int i = 0; i < 6; ++i) { float f = float(i); data.append(reinterpret_cast<char *>(&f), 4); }
    }
    for (float f : {7.0f, 8.0f}) data.append(reinterpret_cast<char *>(&f), 4);
    const std::string header = R"({"enc.q_proj.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
                               R"("conv.pw":{"dtype":"F32","shape":[2,3,1],"data_offsets":[24,48]},)"
                               R"("lstm.weight_ih_l0":{"dtype":"F32","shape":[2],"data_offsets":[48,56]}})";
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header << data;
    return dir.string();
}

//
// tests
//

static void test_gguf(const std::string & path, ggml_backend_dev_t cpu) {
    const auto ml = ModelLoader::open(path);
    CHECK(ml->find_tensor("c.q8_0")->type == GGML_TYPE_Q8_0);
    CHECK((ml->find_tensor("a.f32")->shape == std::vector<int64_t>{3, 2}));

    ggml_tensor * a = ml->require("a.f32", {3, 2});
    ggml_tensor * b = ml->require("b.f16", {-1});        // any length
    ggml_tensor * c = ml->require("c.q8_0", {32, 2});
    CHECK(ml->optional("not.there", {1}) == nullptr);
    ml->ignore_prefix("extra.");
    const auto w = ml->load(cpu);

    CHECK(w->count() == 3 && w->bytes() > 0 && w->device() == cpu);
    CHECK(c->type == GGML_TYPE_Q8_0 && ggml_nbytes(c) == 2 * 34); // two blocks of 32: f16 scale + 32 int8
    const auto av = to_floats(a), bv = to_floats(b), cv = to_floats(c);
    for (int i = 0; i < 6; ++i) CHECK(av[size_t(i)] == float(i));
    for (int i = 0; i < 4; ++i) CHECK(bv[size_t(i)] == 0.5f * float(i));
    for (int i = 0; i < 64; ++i) CHECK(std::fabs(cv[size_t(i)] - std::sin(float(i))) < 0.01f);
    CHECK_THROWS("load() called twice", ml->load(cpu));
}

static void test_gguf_errors(const std::string & path, ggml_backend_dev_t cpu) {
    // each case starts from a freshly opened checkpoint
    auto fresh = [&] { return ModelLoader::open(path); };

    CHECK_THROWS("missing tensor 'nope'", fresh()->require("nope", {1}));
    CHECK_THROWS("expected shape [2, 3], file has [3, 2]", fresh()->require("a.f32", {2, 3}));
    CHECK_THROWS("expected shape [3], file has [3, 2]", fresh()->require("a.f32", {3}));
    CHECK_THROWS("declared twice", { auto ml = fresh(); ml->require("a.f32", {3, 2}); ml->require("a.f32", {3, 2}); });
    CHECK_THROWS("no device", fresh()->load(nullptr));

    // every tensor of the file must be used
    CHECK_THROWS("not used by the model: extra.x", {
        auto ml = fresh();
        ml->require("a.f32", {3, 2}); ml->require("b.f16", {4}); ml->require("c.q8_0", {32, 2});
        ml->load(cpu);
    });
    CHECK_THROWS("4 tensor(s) not used", fresh()->load(cpu));

    // a cut-off file is caught before anything is allocated
    const fs::path cut = fs::path(path).parent_path() / "cut.gguf";
    fs::copy_file(path, cut, fs::copy_options::overwrite_existing);
    const uint64_t c_offset = fresh()->find_tensor("c.q8_0")->offset;
    fs::resize_file(cut, c_offset + 10); // into the data of c.q8_0
    CHECK_THROWS("truncated", {
        const auto ml = ModelLoader::open(cut.string()); // the header is intact
        ml->require("a.f32", {3, 2}); ml->require("b.f16", {4}); ml->require("c.q8_0", {32, 2});
        ml->ignore_prefix("extra.");
        ml->load(cpu);
    });
}

static void test_safetensors(const std::string & dir, ggml_backend_dev_t cpu) {
    {
        const auto ml = ModelLoader::open(dir);
        // PyTorch [2, 3] is ggml {3, 2}; the bytes are the same
        CHECK((ml->find_tensor("w")->shape == std::vector<int64_t>{3, 2}));
        CHECK(ml->find_tensor("h")->type == GGML_TYPE_BF16);
        CHECK(ml->find_tensor("step")->type == GGML_TYPE_COUNT);

        ggml_tensor * w = ml->require("w", {3, 2});
        const auto h = ml->read_host("h", {2});
        ml->ignore_prefix("step");
        const auto loaded = ml->load(cpu);
        const auto wv = to_floats(w);
        for (int i = 0; i < 6; ++i) CHECK(wv[size_t(i)] == float(i)); // row 1, column 0 of [2, 3] is element 3
        CHECK(w->ne[0] == 3 && w->ne[1] == 2);
        CHECK(h.size() == 2 && h[0] == 1.5f && h[1] == -2.0f);
        CHECK(loaded->count() == 1); // read_host tensors stay on the host
    }

    CHECK_THROWS("type I64, which ggml cannot load", ModelLoader::open(dir)->require("step", {1}));
    CHECK_THROWS("not used by the model: step", {
        const auto ml = ModelLoader::open(dir);
        ml->require("w", {3, 2}); ml->require("h", {2});
        ml->load(cpu);
    });
}

// Declarations that change what a file tensor becomes: stacked on another, converted to
// float32; and a file of the folder the model does not read.
static void test_declarations(const std::string & hf_dir, const std::string & st_dir, ggml_backend_dev_t cpu) {
    {
        const auto ml = ModelLoader::open(hf_dir);
        // two [2, 3] projections as one [4, 3]: ggml {3, 4}, the second's rows after the first's
        ggml_tensor * qp = ml->require_stacked("enc.q_and_pw", {{"enc.q_proj.weight", {3, 2}}, {"conv.pw", {3, 2}}});
        ml->require("lstm.weight_ih_l0", {2});
        const auto loaded = ml->load(cpu);
        CHECK(qp->type == GGML_TYPE_F32 && qp->ne[0] == 3 && qp->ne[1] == 4);
        const auto v = to_floats(qp);
        for (int i = 0; i < 12; ++i) CHECK(v[size_t(i)] == float(i % 6));
        CHECK(loaded->count() == 2); // the stacked tensor is one
    }
    CHECK_THROWS("cannot be stacked on", {
        ModelLoader::open(hf_dir)->require_stacked("x", {{"enc.q_proj.weight", {3, 2}}, {"lstm.weight_ih_l0", {2}}});
    });
    CHECK_THROWS("missing tensor 'nope'", {
        ModelLoader::open(hf_dir)->require_stacked("x", {{"enc.q_proj.weight", {3, 2}}, {"nope", {3, 2}}});
    });
    CHECK_THROWS("declared twice", {
        const auto ml = ModelLoader::open(hf_dir);
        ml->require("conv.pw", {3, 2});
        ml->require_stacked("x", {{"enc.q_proj.weight", {3, 2}}, {"conv.pw", {3, 2}}});
    });
    {
        const auto ml = ModelLoader::open(st_dir);
        ml->require("w", {3, 2});
        ggml_tensor * h = ml->require_f32("h", {2}); // bfloat16 in the file
        ml->ignore_prefix("step");
        const auto loaded = ml->load(cpu);
        CHECK(h->type == GGML_TYPE_F32);
        const auto v = to_floats(h);
        CHECK(v[0] == 1.5f && v[1] == -2.0f);
    }

    // a second weights file in the folder, which the model has no use for
    const fs::path extra = fs::path(st_dir) / "scales.safetensors";
    {
        const std::string header = R"({"scale":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
        const float one = 1.0f;
        std::ofstream out(extra, std::ios::binary);
        const uint64_t n = header.size();
        for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
        out << header;
        out.write(reinterpret_cast<const char *>(&one), 4);
    }
    auto declare = [](ModelLoader & ml) {
        ml.require("w", {3, 2});
        ml.require("h", {2});
        ml.ignore_prefix("step");
    };
    CHECK_THROWS("not used by the model: scale", {
        const auto ml = ModelLoader::open(st_dir);
        declare(*ml);
        ml->load(cpu);
    });
    {
        const auto ml = ModelLoader::open(st_dir);
        declare(*ml);
        ml->ignore_file("scales.safetensors");
        CHECK(ml->load(cpu)->count() == 2);
    }
    fs::remove(extra);
}

// One set of names for both formats: rename(), size-1 dimensions, computed tensors,
// maps and keys in other JSON files.
static void test_one_schema(const std::string & hf_dir, const std::string & gguf, ggml_backend_dev_t cpu) {
    const std::vector<ModelLoader::NameRule> rules = {
        {R"(\.q_proj\.)", ".linear_q."},
        {R"(^lstm\.weight_(ih|hh)_l(\d+)$)", "lstm.$1_l$2.weight"},
    };
    {
        const auto ml = ModelLoader::open(hf_dir);
        ml->rename(Format::GGUF, {{".*", "x"}}); // for the other format: nothing happens
        ml->rename(Format::Safetensors, rules);
        ggml_tensor * q  = ml->require("enc.linear_q.weight", {3, 2});
        ggml_tensor * pw = ml->require("conv.pw", {3, 2});    // the file's {1, 3, 2}: same bytes
        ggml_tensor * l  = ml->require("lstm.ih_l0.weight", {2});
        ggml_tensor * pe = ml->computed("pos", {2, 2}, {1, 2, 3, 4});
        const auto loaded = ml->load(cpu);
        CHECK(loaded->count() == 4);
        CHECK(pw->ne[0] == 3 && pw->ne[1] == 2 && pw->ne[2] == 1); // the declared shape
        const auto qv = to_floats(q), pv = to_floats(pw), lv = to_floats(l), ev = to_floats(pe);
        for (int i = 0; i < 6; ++i) CHECK(qv[size_t(i)] == float(i) && pv[size_t(i)] == float(i));
        CHECK(lv[0] == 7.0f && lv[1] == 8.0f);
        CHECK((ev == std::vector<float>{1, 2, 3, 4}));

        // hparams: an object of ids is an array in id order; a map; another file
        CHECK((ml->get_str_array({nullptr, "vocab"}) == std::vector<std::string>{"a", "b", "c"}));
        auto langs = ml->get_str_int_map({nullptr, "langs"});
        std::sort(langs.begin(), langs.end());
        CHECK((langs == std::vector<std::pair<std::string, int64_t>>{{"auto", 5}, {"en", 0}, {"en-US", 0}}));
        CHECK(ml->get_u32({nullptr, "processor_config.json:feature_extractor.n_fft"}) == 512);
        CHECK(ml->get_u32({nullptr, "processor_config.json:feature_extractor.hop"}, 7) == 7);
        CHECK(ml->get_u32({nullptr, "missing.json:x"}, 9) == 9);
        CHECK_THROWS("ids 0 .. n-1", ml->get_str_array({nullptr, "bad_vocab"}));
        CHECK((ml->get_int_array({nullptr, "durations"}) == std::vector<int64_t>{0, 1, 2, 4}));
        CHECK_THROWS("not an array of integers", ml->get_int_array({nullptr, "vocab"}));
        CHECK_THROWS("missing hparam", ml->get_int_array({nullptr, "no_such"}));
    }
    auto fresh = [&] {
        auto ml = ModelLoader::open(hf_dir);
        ml->rename(Format::Safetensors, rules);
        return ml;
    };
    // errors name the tensor as the model declares it and as the file has it
    CHECK_THROWS("tensor 'enc.linear_q.weight' ('enc.q_proj.weight' in the file): expected shape [2, 3]",
                 fresh()->require("enc.linear_q.weight", {2, 3}));
    CHECK_THROWS("missing tensor 'enc.q_proj.weight'", fresh()->require("enc.q_proj.weight", {3, 2}));
    CHECK_THROWS("not used by the model: enc.linear_q.weight", {
        auto ml = fresh();
        ml->require("conv.pw", {3, 2}); ml->require("lstm.ih_l0.weight", {2});
        ml->load(cpu);
    });
    CHECK_THROWS("both renamed to 'w'", {
        auto ml = ModelLoader::open(hf_dir);
        ml->rename(Format::Safetensors, {{"^.*$", "w"}});
        ml->require("w", {3, 2});
    });
    CHECK_THROWS("rename() after", { auto ml = fresh(); ml->require("conv.pw", {3, 2}); ml->rename(Format::Safetensors, rules); });
    CHECK_THROWS("needs 4 values, got 3", fresh()->computed("pos", {2, 2}, {1, 2, 3}));

    // GGUF has no map type: "key:value" strings
    const auto g = ModelLoader::open(gguf);
    CHECK((g->get_str_int_map({"test.map", nullptr}) ==
           std::vector<std::pair<std::string, int64_t>>{{"en-US", 0}, {"en", 0}, {"auto", 101}}));
    CHECK_THROWS("entry 'en' is not key:integer", g->get_str_int_map({"test.bad_map", nullptr}));
    CHECK((g->get_int_array({"test.durations", nullptr}) == std::vector<int64_t>{0, 1, 2, -4}));
    CHECK_THROWS("expected integers", g->get_int_array({"test.map", nullptr}));
}

static void test_devices() {
    CHECK(find_device("cpu") == find_device("CPU"));
    CHECK(find_device("") != nullptr);
    CHECK_THROWS("no device named NoSuchGPU", find_device("NoSuchGPU"));
}

// the official checkpoint: every tensor declared, shape-checked and loaded
static void test_nemotron(const std::string & path) {
    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(path, opts);
    const std::string d = model->describe();
    std::printf("nemotron: %s\n", d.c_str());
    CHECK(d.find("657 tensors") != std::string::npos);                // in the file
    CHECK(d.find("weights: 656 tensors, ") != std::string::npos);     // on the device: 655 weights and the
    CHECK(d.find("MiB on CPU") != std::string::npos);                 // computed positional encoding
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";
    init_backends();
    ggml_backend_dev_t cpu = find_device("CPU");

    const std::string gguf = write_gguf(dir);
    test_gguf(gguf, cpu);
    test_gguf_errors(gguf, cpu);
    const std::string st_dir = write_safetensors(dir / "weights_st"), hf_dir = write_hf_style(dir / "weights_hf");
    test_safetensors(st_dir, cpu);
    test_one_schema(hf_dir, gguf, cpu);
    test_declarations(hf_dir, st_dir, cpu);
    test_devices();

    if (const char * path = std::getenv("VWEDJAT_TEST_NEMOTRON")) {
        test_nemotron(path);
    } else {
        std::printf("skipped the Nemotron checkpoint (set VWEDJAT_TEST_NEMOTRON)\n");
    }
    return 0;
}
