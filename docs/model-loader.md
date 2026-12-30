# Model loading

[The registry](../src/models/registry.cpp) tries registered loaders until one
recognizes the checkpoint. A non-matching loader returns null. A matching
loader validates the variant and dimensions. An unsupported variant must
fail before inference. Inspection can use metadata alone. Loading for
execution also allocates weights on the selected device.

## Tensor contract

[ModelLoader](../src/core/model_loader.hpp) supplies one interface over
[GGUF](../src/core/gguf_loader.cpp) and [safetensors](../src/core/safetensors_loader.cpp).
A model maps metadata keys and tensor names before declaring its weights.
ggml dimensions start with the innermost dimension. A PyTorch matrix with
shape `[out, in]` therefore becomes `{in, out}`.

Declare required and optional tensors from validated dimensions. A computed
tensor has an explicit shape and values. Ignore only tensors the implementation
does not use. Missing required tensors, incompatible shapes, truncated data
and unexplained weights are errors. Keep model-specific aliases in the model.

## Checkpoint examples

- **Zipformer.** The [converter](../tools/convert/zipformer_to_safetensors.py)
  exports an offline icefall transducer to a model directory with configuration,
  tokens and safetensors weights.
- **Nemotron, GGUF:** NVIDIA publishes `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` in
  [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
  Other GGUFs of this model on Hugging Face use other schemas and do not load.
- **Nemotron, safetensors:** the same repo's `model.safetensors` (F32) with transformers'
  `config.json`, `processor_config.json` and `tokenizer.json`. Its tensors are renamed to the
  GGUF names (`hf_tensor_names()`); every weight matches the GGUF's within Q8_0 rounding, and
  the transcripts match (`tests/test_nemotron.cpp`).
- Neither Nemotron checkpoint needs to store the positional encoding or the mel filterbank:
  the model computes both, as transformers does. NVIDIA's GGUF stores them; they are ignored.
- **CosyVoice3:** has no upstream export. The keys in `cosyvoice_3_tts_streaming.cpp` define what our converter must write.
