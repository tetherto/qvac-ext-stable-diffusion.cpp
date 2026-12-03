#ifndef __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_COREML_RUNNER_HPP__
#define __SD_MODEL_DIFFUSION_QWEN_IMAGE_2_1_COREML_RUNNER_HPP__

#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "model/diffusion/qwen_image_2_1.hpp"
#ifdef SD_USE_COREML
#include "qwen_image_coreml.h"
#endif

// Qwen-Image-2.1 whose steps after the first run on Core ML (coreml_diffusion_path).
// The first step of each sampling run computes the prefix (prompt and reference images) with GGML and caches its
// K/V; those are copied to the Core ML model once, and every later step only runs the target image's tokens.
// Sizes and prefix lengths the Core ML model was not exported for, prefix caches in other types than F16 and F32,
// and runs without a prefix cache use GGML throughout. The copies are released when sampling ends.
// SDCPP_QWEN21_CAPTURE_DIR writes the first cached-prefix GGML step (inputs, prefix and output) to that new
// folder for script/coreml/export_qwen_image_21_coreml.py to check against.
struct QwenImage21CoreMLRunner : public Qwen::QwenImage21Runner {
    struct CaptureFile {
        std::string name;
        std::vector<char> bytes;
    };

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
        } else if (!qwen_image_coreml_check_dims(coreml, config.num_layers, config.hidden_size, config.head_dim,
                                                 config.in_channels, &error)) {
            LOG_ERROR("Core ML Qwen-Image-2.1 model does not match the weights: %s", error.c_str());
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

    static bool prefix_type_supported(ggml_type type) { return type == GGML_TYPE_F16 || type == GGML_TYPE_F32; }

    // Reads a cached prefix tensor ([hidden, P], F32 or F16) as IEEE half floats in its own element order into
    // dst, which holds capacity values.
    static bool read_prefix(ggml_tensor* tensor, int64_t hidden_size, int64_t prefix_length, uint16_t* dst,
                            size_t capacity) {
        const int64_t n = hidden_size * prefix_length;
        if (tensor == nullptr || n <= 0 || ggml_nelements(tensor) != n || static_cast<size_t>(n) != capacity ||
            !prefix_type_supported(tensor->type))
            return false;
        if (tensor->type == GGML_TYPE_F16) {
            ggml_backend_tensor_get(tensor, dst, 0, n * sizeof(uint16_t));
            return true;
        }
        std::vector<float> values(n);
        ggml_backend_tensor_get(tensor, values.data(), 0, n * sizeof(float));
        ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t*>(dst), n);
        return true;
    }

    ggml_tensor* prefix_tensor(const Qwen::QwenImage21PrefixCache& cache, int layer, bool is_v) {
        return get_cache_tensor_by_name(cache.name + "." + std::to_string(layer) + (is_v ? ".v" : ".k"));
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

    static CaptureFile capture_file(const std::string& name, const void* data, size_t bytes) {
        const char* begin = static_cast<const char*>(data);
        return {name, std::vector<char>(begin, begin + bytes)};
    }

    // Appends every layer's prefix K and V as prefix_<k|v>_<layer>.f16; false when one cannot be read.
    static bool append_prefix_files(int layers,
                                    size_t values_per_tensor,
                                    const std::function<bool(int layer, bool is_v, uint16_t* dst, size_t count)>& read,
                                    std::vector<CaptureFile>& files) {
        std::vector<uint16_t> half(values_per_tensor);
        for (int i = 0; i < layers; ++i) {
            for (bool is_v : {false, true}) {
                if (!read(i, is_v, half.data(), half.size()))
                    return false;
                files.push_back(capture_file(std::string("prefix_") + (is_v ? "v" : "k") + "_" + std::to_string(i) + ".f16",
                                             half.data(), half.size() * sizeof(uint16_t)));
            }
        }
        return true;
    }

    // Writes files into dir, which must not exist yet, and manifest.json after all of them, so a folder without a
    // manifest is an incomplete capture.
    static bool write_capture(const std::filesystem::path& dir,
                              const std::vector<CaptureFile>& files,
                              const std::string& manifest,
                              std::string* error) {
        std::error_code ec;
        if (std::filesystem::exists(dir, ec) || ec) {
            *error = dir.string() + " already exists; captures go to a new folder";
            return false;
        }
        if (!std::filesystem::create_directories(dir, ec) || ec) {
            *error = "could not create " + dir.string() + (ec ? ": " + ec.message() : "");
            return false;
        }
        auto write = [&](const std::string& name, const char* data, size_t bytes) {
            std::ofstream file(dir / name, std::ios::binary);
            file.write(data, static_cast<std::streamsize>(bytes));
            file.close();
            if (file.fail())
                *error = "could not write " + (dir / name).string();
            return !file.fail();
        };
        for (const CaptureFile& f : files) {
            if (!write(f.name, f.bytes.data(), f.bytes.size()))
                return false;
        }
        return write("manifest.json", manifest.data(), manifest.size());
    }

    void capture(const std::filesystem::path& dir,
                 const sd::Tensor<float>& x,
                 float timestep,
                 const Qwen::QwenImage21PrefixCache& cache,
                 const std::vector<float>& cos,
                 const std::vector<float>& sin,
                 const sd::Tensor<float>& output) {
        std::vector<CaptureFile> files;
        files.push_back(capture_file("latent.f32", x.data(), x.numel() * sizeof(float)));
        files.push_back(capture_file("timestep.f32", &timestep, sizeof(float)));
        files.push_back(capture_file("rope_cos.f32", cos.data(), cos.size() * sizeof(float)));
        files.push_back(capture_file("rope_sin.f32", sin.data(), sin.size() * sizeof(float)));
        files.push_back(capture_file("output.f32", output.data(), output.numel() * sizeof(float)));
        auto read = [&](int layer, bool is_v, uint16_t* dst, size_t count) {
            return read_prefix(prefix_tensor(cache, layer, is_v), config.hidden_size, cache.prefix_length, dst, count);
        };
        if (!append_prefix_files(config.num_layers, static_cast<size_t>(config.hidden_size * cache.prefix_length), read,
                                 files)) {
            LOG_ERROR("Qwen-Image-2.1: could not read the cached prefix (%s); nothing captured",
                      ggml_type_name(cache.type));
            return;
        }
        const std::string manifest = "{\"latent\": [1, " + std::to_string(x.shape()[2]) + ", " +
                                     std::to_string(x.shape()[1]) + ", " + std::to_string(x.shape()[0]) +
                                     "], \"prefix_length\": " + std::to_string(cache.prefix_length) +
                                     ", \"layers\": " + std::to_string(config.num_layers) + "}\n";
        std::string error;
        if (!write_capture(dir, files, manifest, &error)) {
            LOG_ERROR("Qwen-Image-2.1 capture failed: %s", error.c_str());
            return;
        }
        LOG_INFO("Qwen-Image-2.1: captured a cached-prefix step to %s", dir.string().c_str());
    }

    bool compute_cached_prefix_step(const sd::Tensor<float>& x,
                                    const sd::Tensor<float>& timesteps,
                                    const Qwen::QwenImage21PrefixCache& cache,
                                    const sd::Tensor<float>& pe,
                                    sd::Tensor<float>& result) override {
        const int64_t w = x.shape()[0], h = x.shape()[1], tokens = w * h, pairs = config.head_dim / 2;
        const char* capture_dir = std::getenv("SDCPP_QWEN21_CAPTURE_DIR");
        if (capture_dir && capture_dir[0] != '\0' && !captured) {
            // Run this step on GGML and record it once compute() has its output.
            captured          = true;
            pending           = std::make_unique<PendingCapture>();
            pending->cache    = cache;
            pending->timestep = timesteps.data()[0];
            split_rope(pe, tokens, pairs, pending->cos, pending->sin);
            return false;
        }
#ifdef SD_USE_COREML
        if (coreml == nullptr || pe.numel() != 4 * tokens * pairs)
            return false;
        if (!prefix_type_supported(cache.type) || !qwen_image_coreml_supports(coreml, h, w, cache.prefix_length)) {
            LOG_DEBUG("Core ML Qwen-Image-2.1: no function for a %" PRId64 "x%" PRId64 " image with a %" PRId64
                      "-token %s prefix; using GGML",
                      w * 16, h * 16, cache.prefix_length, ggml_type_name(cache.type));
            return false;
        }
        std::string error;
        if (!qwen_image_coreml_has_prefix(coreml, cache.name, cache.prefix_length)) {
            // The prefix was just stored by a GGML step; copy it once per sampling run.
            const int64_t start_ms = ggml_time_ms();
            auto fill              = [&](int layer, bool is_v, uint16_t* dst, size_t count) {
                return read_prefix(prefix_tensor(cache, layer, is_v), config.hidden_size, cache.prefix_length, dst, count);
            };
            if (!qwen_image_coreml_store_prefix(coreml, cache.name, cache.prefix_length, fill, &error)) {
                LOG_ERROR("Core ML Qwen-Image-2.1: %s", error.c_str());
                return true;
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
            return true;
        }
        for (int64_t i = 0; i < output.numel(); ++i) {
            if (!std::isfinite(output.data()[i])) {
                LOG_ERROR("Core ML Qwen-Image-2.1 returned a non-finite value");
                return true;
            }
        }
        LOG_DEBUG("Core ML Qwen-Image-2.1 step took %lld ms", static_cast<long long>(ggml_time_ms() - start_ms));
        result = std::move(output);
        return true;
#else
        (void)result;
        return false;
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

    void runner_end() override {
#ifdef SD_USE_COREML
        const size_t released = qwen_image_coreml_drop_prefixes(coreml);
        if (released > 0)
            LOG_DEBUG("Core ML Qwen-Image-2.1: released %zu cached prefix(es)", released);
#endif
        Qwen::QwenImage21Runner::runner_end();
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
