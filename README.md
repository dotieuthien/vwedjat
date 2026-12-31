<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="128" alt="vwedjat logo: the wedjat eye over a V">
  </picture>
</p>

<h3 align="center">vwedjat · Fast speech inference and serving with ggml</h3>

<p align="center">
| <a href="https://dotieuthien.github.io/vwedjat/docs/"><b>Documentation</b></a>
| <a href="https://dotieuthien.github.io/vwedjat/docs/models/"><b>Models</b></a>
| <a href="https://github.com/dotieuthien/vwedjat/releases"><b>Releases</b></a>
| <a href="https://dotieuthien.github.io/vwedjat/blog/"><b>Blog</b></a> |
</p>

<p align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

---

vwedjat is a lightweight C++17 inference engine for speech models built on
[ggml](https://github.com/ggml-org/ggml). Run it on a laptop or serve many users from one GPU.

- **CPU, CUDA and Metal** in a single binary per platform, with no Python runtime.
- **Streaming and offline ASR** through an OpenAI-compatible API and a built-in web UI.
- **Independent batching at each stage** for concurrent streams and file uploads.
- **GGUF and safetensors** from local files or the Hugging Face Hub.

## Models

| Model | Task | Status |
|---|---|---|
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | Streaming ASR · multilingual | [Available](https://dotieuthien.github.io/vwedjat/docs/models/nemotron/) |
| [Zipformer](https://huggingface.co/dotieuthien/zipformer-en) | Offline ASR · English | [Available](https://dotieuthien.github.io/vwedjat/docs/models/zipformer/) |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Offline ASR · 14 languages | [Available](https://dotieuthien.github.io/vwedjat/docs/models/cohere-transcribe-2/) |
| CosyVoice3 | Text to speech | In development |
| ZeroTTS | Text to speech | Planned |
| Moshi | Full-duplex speech | Planned |

## Getting started

[Download a release](https://github.com/dotieuthien/vwedjat/releases) for Apple silicon or Linux x86-64
(CPU or CUDA). Extract the package and open a terminal in its directory.
See [installation](https://dotieuthien.github.io/vwedjat/docs/installation/) for build instructions and CUDA dependencies.

Choose one command. The first run downloads the files from Hugging Face and caches them.
`--model` picks the repository, `:Q8_0` the quantization and `--load-format` the format of the weights.
For local files and device options, see the model guides above.

**Stream speech with Nemotron**

```sh
# GGUF (Q8_0)
./vwedjat serve --model nvidia/nemotron-3.5-asr-streaming-0.6b:Q8_0 --load-format gguf

# Or use safetensors (FP32)
./vwedjat serve --model nvidia/nemotron-3.5-asr-streaming-0.6b --load-format safetensors
```

**Transcribe recordings with Zipformer**

```sh
./vwedjat serve --model dotieuthien/zipformer-en --load-format safetensors
```

**Transcribe recordings in 14 languages with Cohere Transcribe 2.0**

```sh
# GGUF (Q8_0). vwedjat downloads the decoder and its matching mmproj encoder.
./vwedjat serve --model ggml-org/cohere-transcribe-2.0-GGUF:Q8_0 --load-format gguf

# Or use safetensors (BF16)
./vwedjat serve --model CohereLabs/cohere-transcribe-2.0 --load-format safetensors
```

Open [localhost:8080](http://localhost:8080) to try the model. To transcribe a 16 kHz mono WAV
file from another terminal, run the following command.

```sh
curl -fsS http://localhost:8080/v1/audio/transcriptions -F file=@speech.wav
```

For Cohere, add `-F language=en` to the curl command for English, or omit it for automatic language detection.

## Documentation

- [Model guides](https://dotieuthien.github.io/vwedjat/docs/models/) · Devices, batch sizes and GPU memory
- [Server API](https://dotieuthien.github.io/vwedjat/docs/server/) · File uploads and realtime WebSockets
- [Benchmarking](https://dotieuthien.github.io/vwedjat/docs/benchmarking/) · Streaming, burst and sustained loads
- [Metrics and tracing](https://dotieuthien.github.io/vwedjat/docs/monitoring/) · Prometheus, Grafana and Perfetto
- [Developer guide](docs/development.md) · Architecture and adding a model

## License

vwedjat is licensed under the [MIT License](LICENSE). Files marked
[Apache-2.0](licenses/Apache-2.0.txt) retain that license. Third-party code retains the
copyright and license notices in its source files. Model weights are subject to the
terms published by their providers.
