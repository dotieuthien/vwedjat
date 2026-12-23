<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="128" alt="vwedjat logo: the wedjat eye over a V">
  </picture>
</p>

<h3 align="center">Fast speech model serving on ggml, from a laptop to a GPU server</h3>

<p align="center">
| <a href="https://dotieuthien.github.io/vwedjat/docs/"><b>Documentation</b></a>
| <a href="https://dotieuthien.github.io/vwedjat/docs/quickstart/"><b>Quick Start</b></a>
| <a href="https://dotieuthien.github.io/vwedjat/docs/models/"><b>Models</b></a>
| <a href="https://dotieuthien.github.io/vwedjat/blog/"><b>Blog</b></a> |
</p>

<p align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>

---

## News

- [2026/12] Offline Zipformer ASR: from one request at a time to 768 users on one RTX 3060.
  [[Blog](https://dotieuthien.github.io/vwedjat/blog/zipformer-asr-offline/)]

## About

vwedjat is an inference engine for speech models, written in C++17 on
[ggml](https://github.com/ggml-org/ggml). One binary runs a model on a laptop for a personal
app, or behind an OpenAI-compatible server for a service with many users.

- **CPU, CUDA and Metal**, through ggml, with no Python at runtime.
- **Checkpoints as published**: a `.gguf` file, a `config.json` + safetensors folder, or a
  Hugging Face repo, cached where vLLM and the Python tools find it.
- **Many streams at once**: each model is a pipeline of stages, each batching on its own
  scheduler, after the design of [SGLang-Omni](https://github.com/sgl-project/sglang-omni).
- **OpenAI-compatible API**: `/v1/audio/transcriptions`, live transcription on `/v1/realtime`,
  `/v1/audio/speech`, and a web UI to try the models.
- **Measured**: Prometheus metrics, a Grafana dashboard, and a load client for accuracy and
  capacity on public test sets.

## Getting Started

Download a [release](https://github.com/dotieuthien/vwedjat/releases) (macOS on Apple silicon,
Linux x64, Linux x64 with CUDA) and run it:

```sh
curl -fsSL https://github.com/dotieuthien/vwedjat/releases/latest/download/vwedjat-linux-x64.tar.gz | tar xz
cd vwedjat-*-linux-x64
./vwedjat serve --model nvidia/nemotron-3.5-asr-streaming-0.6b:Q8_0
curl localhost:8080/v1/audio/transcriptions -F file=@speech.wav
```

Or build from source:

```sh
git clone https://github.com/dotieuthien/vwedjat && cd vwedjat
cmake --preset cpu-release && cmake --build --preset cpu-release   # or cuda-release, metal-release
```

Open http://localhost:8080 to upload audio, or record and see the text as you speak. See
[Installation](https://dotieuthien.github.io/vwedjat/docs/installation/),
[Quick start](https://dotieuthien.github.io/vwedjat/docs/quickstart/) and the
[command line](https://dotieuthien.github.io/vwedjat/docs/cli/) for more.

## Models

| Model | Task |
|---|---|
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | speech recognition, streaming, multilingual |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | speech recognition, whole utterance, 25 European languages; long audio in chunks |
| [Cohere Transcribe 2 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | speech recognition, whole utterance, 14 languages; long audio in chunks |
| [Streaming Zipformer](https://huggingface.co/dotieuthien/zipformer-streaming-en) (icefall, LibriSpeech) | speech recognition, streaming, English |
| [Zipformer](https://huggingface.co/dotieuthien/zipformer-en) (icefall, LibriSpeech) | speech recognition, whole utterance, English; long audio in chunks |
| CosyVoice3 | text to speech (in progress) |

The [model list](https://dotieuthien.github.io/vwedjat/docs/models/) has the checkpoints and
pipelines.

## Contributing

[docs/development.md](docs/development.md) explains the runtime, the code layout and how to
add a model; [AGENTS.md](AGENTS.md) has the checklist for a change.

## License

[MIT](LICENSE). Files ported from other projects keep their original license, named in
their header ([Apache-2.0](licenses/Apache-2.0.txt) or MIT).
