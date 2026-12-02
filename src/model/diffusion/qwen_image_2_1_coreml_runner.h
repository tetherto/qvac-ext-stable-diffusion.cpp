#ifndef __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_COREML_RUNNER_H__
#define __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_COREML_RUNNER_H__

#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <fstream>
#include <string>
#include <vector>

#include "model/diffusion/qwen_image_2_1.hpp"
#ifdef SD_USE_COREML
#include "qwen_image_coreml.h"
#endif

// Qwen-Image-2.1 whose steps after the first run on Core ML (coreml_diffusion_path).
// The first step of each sampling run computes the prefix (prompt and reference images) with GGML and caches its
// K/V; those are copied to the Core ML model once, and every later step only runs the target image's tokens.
// Sizes the Core ML model was not exported for, and runs without a prefix cache, use GGML throughout.
// SDCPP_QWEN21_CAPTURE_DIR writes the first cached-prefix GGML step (inputs, prefix and output) for
// script/export_qwen_image_21_coreml.py to check against.
struct QwenImage21CoreMLRunner : public Qwen::QwenImage21Runner {
    bool coreml_requested = false;
    std::string coreml_path;
#ifdef SD_USE_COREML
    QwenImageCoreMLModel* coreml = nullptr;
#endif
    bool captured = false;

    QwenImage21CoreMLRunner(ggml_backend_t backend,
                            const String2TensorStorage& weights,
                            const std::string& prefix,
                            std::shared_ptr<RunnerWeightManager> weight_manager,
                            const char* model_args,
                            const char* coreml_model_path)
        : Qwen::QwenImage21Runner(backend, weights, prefix, weight_manager, model_args) {
        coreml_requested = coreml_model_path && coreml_model_path[0] != '\0';
        if (!coreml_requested)
            return;
        coreml_path = coreml_model_path;
#ifdef SD_USE_COREML
        const int64_t start_ms = ggml_time_ms();
        std::string error;
        coreml = qwen_image_coreml_open(coreml_model_path, &error);
        if (coreml == nullptr) {
            LOG_ERROR("Core ML Qwen-Image-2.1 model load failed: %s", error.c_str());
        } else if (qwen_image_coreml_layers(coreml) != config.num_layers) {
            LOG_ERROR("Core ML Qwen-Image-2.1 model takes %d layers of prefix K/V, the model has %d",
                      qwen_image_coreml_layers(coreml), config.num_layers);
            qwen_image_coreml_close(coreml);
            coreml = nullptr;
        } else {
            LOG_INFO("Using Core ML Qwen-Image-2.1 denoiser: %s (opened in %.2f s)", coreml_model_path,
                     (ggml_time_ms() - start_ms) / 1000.0);
        }
#else
        LOG_ERROR("coreml_diffusion_path requires a build with SD_COREML=ON");
#endif
    }

    ~QwenImage21CoreMLRunner() override {
#ifdef SD_USE_COREML
        qwen_image_coreml_close(coreml);
#endif
    }

    bool is_coreml_requested() const { return coreml_requested; }
    bool is_coreml_ready() const {
#ifdef SD_USE_COREML
        return coreml != nullptr;
#else
        return false;
#endif
    }

    // Reads a cached prefix tensor ([hidden, P], F32 or F16) as IEEE half floats in its own element order.
    bool read_prefix(ggml_tensor* tensor, int64_t prefix_length, uint16_t* dst) {
        const int64_t n = config.hidden_size * prefix_length;
        if (tensor == nullptr || ggml_nelements(tensor) != n)
            return false;
        if (tensor->type == GGML_TYPE_F16) {
            ggml_backend_tensor_get(tensor, dst, 0, n * sizeof(uint16_t));
            return true;
        }
        if (tensor->type != GGML_TYPE_F32)
            return false;
        std::vector<float> values(n);
        ggml_backend_tensor_get(tensor, values.data(), 0, n * sizeof(float));
        ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t*>(dst), n);
        return true;
    }

    // rope_pe holds [[cos, -sin], [sin, cos]] per token and frequency.
    static void split_rope(const sd::Tensor<float>& pe, int64_t tokens, int64_t pairs, std::vector<float>& cos,
                           std::vector<float>& sin) {
        cos.resize(tokens * pairs);
        sin.resize(tokens * pairs);
        const float* values = pe.data();
        for (int64_t i = 0; i < tokens * pairs; ++i) {
            cos[i] = values[4 * i + 0];
            sin[i] = values[4 * i + 2];
        }
    }

    void capture(const std::filesystem::path& dir,
                 const sd::Tensor<float>& x,
                 float timestep,
                 const Qwen::QwenImage21PrefixCache& cache,
                 const std::vector<float>& cos,
                 const std::vector<float>& sin,
                 const sd::Tensor<float>& output) {
        std::error_code error;
        std::filesystem::create_directories(dir, error);
        auto write = [&](const std::string& name, const void* data, size_t bytes) {
            std::ofstream file(dir / name, std::ios::binary);
            file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        };
        write("latent.f32", x.data(), x.numel() * sizeof(float));
        write("timestep.f32", &timestep, sizeof(float));
        write("rope_cos.f32", cos.data(), cos.size() * sizeof(float));
        write("rope_sin.f32", sin.data(), sin.size() * sizeof(float));
        write("output.f32", output.data(), output.numel() * sizeof(float));
        std::vector<uint16_t> half(config.hidden_size * cache.prefix_length);
        for (int i = 0; i < config.num_layers; ++i) {
            for (const char* kind : {"k", "v"}) {
                auto tensor = get_cache_tensor_by_name(cache.name + "." + std::to_string(i) + "." + kind);
                if (read_prefix(tensor, cache.prefix_length, half.data()))
                    write(std::string("prefix_") + kind + "_" + std::to_string(i) + ".f16", half.data(), half.size() * 2);
            }
        }
        std::ofstream manifest(dir / "manifest.json");
        manifest << "{\"latent\": [1, " << x.shape()[2] << ", " << x.shape()[1] << ", " << x.shape()[0]
                 << "], \"prefix_length\": " << cache.prefix_length << ", \"layers\": " << config.num_layers << "}\n";
        LOG_INFO("Qwen-Image-2.1: captured a cached-prefix step to %s", dir.string().c_str());
    }

    std::optional<sd::Tensor<float>> compute_cached_prefix_step(const sd::Tensor<float>& x,
                                                                const sd::Tensor<float>& timesteps,
                                                                const Qwen::QwenImage21PrefixCache& cache,
                                                                const sd::Tensor<float>& pe) override {
        const int64_t w = x.shape()[0], h = x.shape()[1], tokens = w * h, pairs = config.head_dim / 2;
        const char* capture_dir = std::getenv("SDCPP_QWEN21_CAPTURE_DIR");
        if (capture_dir && capture_dir[0] != '\0' && !captured) {
            // Run this step on GGML and record it once compute() has its output.
            captured                = true;
            pending                 = std::make_unique<PendingCapture>();
            pending->cache          = cache;
            pending->timestep       = timesteps.data()[0];
            split_rope(pe, tokens, pairs, pending->cos, pending->sin);
            return std::nullopt;
        }
#ifdef SD_USE_COREML
        if (coreml == nullptr || pe.numel() != 4 * tokens * pairs || !qwen_image_coreml_supports(coreml, h, w))
            return std::nullopt;
        std::string error;
        if (!qwen_image_coreml_has_prefix(coreml, cache.name, cache.prefix_length)) {
            // The prefix was just stored by a GGML step; copy it once per sampling run.
            const int64_t start_ms = ggml_time_ms();
            auto fill              = [&](int layer, bool is_v, uint16_t* dst) {
                auto tensor = get_cache_tensor_by_name(cache.name + "." + std::to_string(layer) + (is_v ? ".v" : ".k"));
                return read_prefix(tensor, cache.prefix_length, dst);
            };
            if (!qwen_image_coreml_store_prefix(coreml, cache.name, cache.prefix_length, fill, &error)) {
                LOG_ERROR("Core ML Qwen-Image-2.1: %s", error.c_str());
                return sd::Tensor<float>();
            }
            LOG_DEBUG("Core ML Qwen-Image-2.1: copied a %" PRId64 "-token prefix in %lld ms", cache.prefix_length,
                      static_cast<long long>(ggml_time_ms() - start_ms));
        }
        std::vector<float> cos, sin;
        split_rope(pe, tokens, pairs, cos, sin);
        sd::Tensor<float> output(x.shape());
        const int64_t start_ms = ggml_time_ms();
        if (!qwen_image_coreml_predict(coreml, cache.name, x.data(), h, w, timesteps.data()[0], cos.data(), sin.data(),
                                       output.data(), &error)) {
            LOG_ERROR("Core ML Qwen-Image-2.1 prediction failed: %s", error.c_str());
            return sd::Tensor<float>();
        }
        for (int64_t i = 0; i < output.numel(); ++i) {
            if (!std::isfinite(output.data()[i])) {
                LOG_ERROR("Core ML Qwen-Image-2.1 returned a non-finite value");
                return sd::Tensor<float>();
            }
        }
        LOG_DEBUG("Core ML Qwen-Image-2.1 step took %lld ms", static_cast<long long>(ggml_time_ms() - start_ms));
        return output;
#else
        return std::nullopt;
#endif
    }

    void prefix_cache_stored(const Qwen::QwenImage21PrefixCache& cache) override {
#ifdef SD_USE_COREML
        // prefix ids repeat across generations, so a new prefix always replaces the copied one.
        if (coreml != nullptr)
            qwen_image_coreml_drop_prefix(coreml, cache.name);
#else
        (void)cache;
#endif
    }

    struct PendingCapture {
        Qwen::QwenImage21PrefixCache cache;
        float timestep = 0.f;
        std::vector<float> cos, sin;
    };
    std::unique_ptr<PendingCapture> pending;

    sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
        auto output = Qwen::QwenImage21Runner::compute(n_threads, inputs);
        if (pending) {
            if (!output.empty())
                capture(std::getenv("SDCPP_QWEN21_CAPTURE_DIR"), *inputs.x, pending->timestep, pending->cache,
                        pending->cos, pending->sin, output);
            pending.reset();
        }
        return output;
    }
};

#endif
