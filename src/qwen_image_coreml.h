#ifndef __SD_QWEN_IMAGE_COREML_H__
#define __SD_QWEN_IMAGE_COREML_H__

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

// Runs the Qwen-Image-2.1 denoiser for the steps whose prefix (prompt and reference images) is already cached:
// the target image's tokens attend to the cached prefix K/V and to themselves.
// The model (script/export_qwen_image_21_coreml.py) is one .mlmodelc or a folder of chunk<k>.mlmodelc run in
// order. Inputs, in Core ML order (reverse of ggml):
//   latent [1, 64, h, w] f32, timesteps [1] f32 on the [0, 1000] scale,
//   rope_cos and rope_sin [1, 1, h*w, 64] f32 for the target tokens,
//   prefix_k_<i> [1, 32, P, 128] and prefix_v_<i> [1, P, 32, 128] f16 for layer i, P flexible.
// The last chunk returns output [1, 64, h, w] or [1, 64, h*w]. An export with size ranges on latent takes every
// size up to their upper bounds; a multifunction model holds one function per fixed image size. The prefix inputs'
// declared ranges bound the prefix lengths a model accepts.
// Compute units default to CPU and GPU; SD_COREML_COMPUTE_UNITS overrides them.
struct QwenImageCoreMLModel;

QwenImageCoreMLModel* qwen_image_coreml_open(const char* path, std::string* error);
void qwen_image_coreml_close(QwenImageCoreMLModel* model);

int qwen_image_coreml_layers(const QwenImageCoreMLModel* model);
// Whether the GGML model's layers, hidden size, head size and latent channels match the Core ML model's.
bool qwen_image_coreml_check_dims(const QwenImageCoreMLModel* model,
                                  int layers,
                                  int64_t hidden_size,
                                  int64_t head_dim,
                                  int64_t channels,
                                  std::string* error);
bool qwen_image_coreml_supports(const QwenImageCoreMLModel* model, int64_t latent_h, int64_t latent_w, int64_t prefix_length);

// Stores one prefix under key. fill(layer, is_v, dst, count) writes layer's K ([32, P, 128]) or V ([P, 32, 128])
// as count IEEE half floats to dst. A stored prefix stays until it is replaced or dropped.
bool qwen_image_coreml_store_prefix(QwenImageCoreMLModel* model,
                                    const std::string& key,
                                    int64_t prefix_length,
                                    const std::function<bool(int layer, bool is_v, uint16_t* dst, size_t count)>& fill,
                                    std::string* error);
bool qwen_image_coreml_has_prefix(QwenImageCoreMLModel* model, const std::string& key, int64_t prefix_length);
void qwen_image_coreml_drop_prefix(QwenImageCoreMLModel* model, const std::string& key);
// Drops every stored prefix and returns how many there were.
size_t qwen_image_coreml_drop_prefixes(QwenImageCoreMLModel* model);

// latent and output are ggml [w, h, 64, 1] (Core ML [1, 64, h, w]); rope is [h*w, 64] cos and sin.
bool qwen_image_coreml_predict(QwenImageCoreMLModel* model,
                               const std::string& prefix_key,
                               const float* latent,
                               int64_t latent_h,
                               int64_t latent_w,
                               float timestep,
                               const float* rope_cos,
                               const float* rope_sin,
                               float* output,
                               std::string* error);

#endif
