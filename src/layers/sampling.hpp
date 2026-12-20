#pragma once

#include <ggml.h>

namespace vwedjat {

// F32 logits [vocab, batch] -> I32 IDs [batch]. Pass F32 draws [1, batch] in
// [0, 1) for a draw, or nullptr for greedy decoding.
ggml_tensor * sample_token(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * uniform,
                           float temperature, int top_k);

} // namespace vwedjat
