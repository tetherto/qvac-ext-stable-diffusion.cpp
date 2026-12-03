#if !__has_feature(objc_arc)
#error "qwen_image_coreml.mm requires Objective-C ARC"
#endif

#include "qwen_image_coreml.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "coreml_utils.h"

namespace qwen_coreml {

    constexpr const char* kTag    = "coreml qwen image";
    constexpr int64_t kChannels   = 64;
    constexpr int64_t kHeads      = 32;
    constexpr int64_t kHeadDim    = 128;
    constexpr int64_t kRopePairs  = kHeadDim / 2;

    struct Function {
        std::string name;  // empty for a single-function model
        int64_t latent_h = 0;  // fixed size, or the largest one when any_size is set
        int64_t latent_w = 0;
        bool any_size    = false;
        int64_t prefix_min = 0;  // prefix lengths every chunk accepts
        int64_t prefix_max = 0;
        NSArray<MLModel*>* __strong stages = nil;  // loaded on first use
    };

    bool is_engine_input(NSString* name) {
        return [name isEqualToString:@"latent"] || [name isEqualToString:@"timesteps"] ||
               [name isEqualToString:@"rope_cos"] || [name isEqualToString:@"rope_sin"] ||
               [name hasPrefix:@"prefix_k_"] || [name hasPrefix:@"prefix_v_"];
    }

    // Every chunk input is an engine input or an earlier chunk's output, and the last chunk returns output.
    bool check_stages(const std::vector<MLModelDescription*>& stages, int* layers, std::string* error) {
        NSMutableSet<NSString*>* produced = [NSMutableSet set];
        int count                         = 0;
        for (size_t i = 0; i < stages.size(); ++i) {
            if (stages[i] == nil) {
                *error = "chunk " + std::to_string(i + 1) + " lacks this function";
                return false;
            }
            for (NSString* name in stages[i].inputDescriptionsByName) {
                if ([name hasPrefix:@"prefix_k_"])
                    ++count;
                if (![produced containsObject:name] && !is_engine_input(name)) {
                    *error = "chunk " + std::to_string(i + 1) + " takes '" + name.UTF8String +
                             "', which is neither an engine input nor an earlier chunk's output";
                    return false;
                }
            }
            [produced addObjectsFromArray:stages[i].outputDescriptionsByName.allKeys];
        }
        if (stages.back().outputDescriptionsByName[@"output"] == nil) {
            *error = "the last chunk has no 'output'";
            return false;
        }
        *layers = count;
        return true;
    }

    // Core ML reports a size range as its lower bound and the number of sizes in it.
    int64_t range_max(NSRange range) {
        if (range.length == 0 || range.length >= static_cast<NSUInteger>(INT64_MAX - range.location))
            return INT64_MAX;
        return static_cast<int64_t>(range.location + range.length - 1);
    }

    // A latent input declared with size ranges (export --size any) takes every size up to the ranges' upper bounds.
    bool latent_size(const std::vector<MLModelDescription*>& stages, int64_t* h, int64_t* w, bool* any_size) {
        for (MLModelDescription* stage : stages) {
            MLFeatureDescription* latent = stage.inputDescriptionsByName[@"latent"];
            std::vector<int64_t> shape   = sd_coreml::declared_shape(latent);
            if (shape.size() != 4 || shape[0] != 1 || shape[1] != kChannels)
                continue;
            MLMultiArrayShapeConstraint* constraint = latent.multiArrayConstraint.shapeConstraint;
            *any_size = constraint.type == MLMultiArrayShapeConstraintTypeRange;
            if (*any_size && constraint.sizeRangeForDimension.count == 4) {
                NSRange rh = constraint.sizeRangeForDimension[2].rangeValue;
                NSRange rw = constraint.sizeRangeForDimension[3].rangeValue;
                *h         = range_max(rh);
                *w         = range_max(rw);
            } else {
                *any_size = false;
                *h        = shape[2];
                *w        = shape[3];
            }
            return true;
        }
        return false;
    }

    // Every prefix_k_<i> must be [1, 32, P, 128] and every prefix_v_<i> [1, P, 32, 128]; P's bounds are those all of
    // them accept.
    bool prefix_bounds(const std::vector<MLModelDescription*>& stages, int64_t* min, int64_t* max, std::string* error) {
        *min = 1;
        *max = INT64_MAX;
        for (MLModelDescription* stage : stages) {
            for (NSString* name in stage.inputDescriptionsByName) {
                const bool is_k = [name hasPrefix:@"prefix_k_"];
                if (!is_k && ![name hasPrefix:@"prefix_v_"])
                    continue;
                MLMultiArrayConstraint* constraint = stage.inputDescriptionsByName[name].multiArrayConstraint;
                std::vector<int64_t> shape         = sd_coreml::declared_shape(stage.inputDescriptionsByName[name]);
                const size_t length_axis           = is_k ? 2 : 1;
                const size_t heads_axis            = is_k ? 1 : 2;
                if (shape.size() != 4 || shape[0] != 1 || shape[heads_axis] != kHeads || shape[3] != kHeadDim) {
                    *error = std::string(name.UTF8String) + " must be " +
                             (is_k ? "[1, 32, P, 128]" : "[1, P, 32, 128]") + ", the model declares " +
                             sd_coreml::shape_str(shape.data(), shape.size());
                    return false;
                }
                int64_t lo = shape[length_axis], hi = shape[length_axis];
                if (constraint.shapeConstraint.type == MLMultiArrayShapeConstraintTypeRange &&
                    constraint.shapeConstraint.sizeRangeForDimension.count == 4) {
                    NSRange range = constraint.shapeConstraint.sizeRangeForDimension[length_axis].rangeValue;
                    lo            = static_cast<int64_t>(range.location);
                    hi            = range_max(range);
                }
                *min = std::max(*min, lo);
                *max = std::min(*max, hi);
            }
        }
        if (*min > *max) {
            *error = "the chunks accept no common prefix length";
            return false;
        }
        return true;
    }

    bool accepts(const Function& f, int64_t h, int64_t w) {
        return f.any_size ? h <= f.latent_h && w <= f.latent_w : h == f.latent_h && w == f.latent_w;
    }

    bool accepts(const Function& f, int64_t h, int64_t w, int64_t prefix_length) {
        return accepts(f, h, w) && prefix_length >= f.prefix_min && prefix_length <= f.prefix_max;
    }

    // The last chunk returns [1, 64, h, w] or, for exports without a fixed size, [1, 64, h * w].
    bool output_shape_ok(MLMultiArray* array, int64_t h, int64_t w) {
        std::vector<int64_t> shape;
        for (NSNumber* d in array.shape)
            shape.push_back(d.longLongValue);
        return shape == std::vector<int64_t>{1, kChannels, h, w} || shape == std::vector<int64_t>{1, kChannels, h * w};
    }

    MLMultiArray* f32_array(const float* data, NSArray<NSNumber*>* shape, std::string* error) {
        NSError* ns_error   = nil;
        MLMultiArray* array = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:&ns_error];
        if (array == nil) {
            *error = ns_error ? ns_error.localizedDescription.UTF8String : "allocation failed";
            return nil;
        }
        std::memcpy(array.dataPointer, data, static_cast<size_t>(array.count) * sizeof(float));
        return array;
    }

}  // namespace qwen_coreml

struct QwenImageCoreMLModel {
    std::vector<NSURL*> urls;
    MLComputeUnits compute_units = MLComputeUnitsCPUAndGPU;
    std::vector<qwen_coreml::Function> functions;
    int layers = 0;
    struct Prefix {
        int64_t length = 0;
        NSDictionary<NSString*, MLFeatureValue*>* __strong values = nil;
    };
    std::map<std::string, Prefix> prefixes;
    std::mutex mutex;

    bool load(qwen_coreml::Function& f, std::string* error) {
        MLModelConfiguration* config = sd_coreml::model_config(compute_units, f.name, qwen_coreml::kTag);
        if (config == nil) {
            *error = "multifunction models need macOS 15";
            return false;
        }
        for (qwen_coreml::Function& other : functions)
            other.stages = nil;  // one size resident at a time
        const auto start                 = std::chrono::steady_clock::now();
        NSMutableArray<MLModel*>* stages = [NSMutableArray array];
        for (NSURL* url : urls) {
            NSError* ns_error = nil;
            MLModel* stage    = [MLModel modelWithContentsOfURL:url configuration:config error:&ns_error];
            if (stage == nil) {
                *error = std::string(url.path.UTF8String) + ": " +
                         (ns_error ? ns_error.localizedDescription.UTF8String : "load failed");
                return false;
            }
            [stages addObject:stage];
        }
        f.stages = stages;
        LOG_INFO("%s: loaded %s on %s in %.2f s", qwen_coreml::kTag, f.name.empty() ? "the model" : f.name.c_str(),
                 sd_coreml::compute_units_name(compute_units),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return true;
    }
};

QwenImageCoreMLModel* qwen_image_coreml_open(const char* path, std::string* error) {
    @autoreleasepool {
        if (path == nullptr || path[0] == '\0') {
            *error = "Core ML model path is empty";
            return nullptr;
        }
        NSString* string_path = [NSString stringWithUTF8String:path];
        std::vector<std::string> paths = {path};
        BOOL is_dir                    = NO;
        NSString* extension            = string_path.pathExtension.lowercaseString;
        if ([[NSFileManager defaultManager] fileExistsAtPath:string_path isDirectory:&is_dir] && is_dir &&
            ![extension isEqualToString:@"mlmodelc"] && ![extension isEqualToString:@"mlpackage"]) {
            paths = sd_coreml::find_chunks(path, qwen_coreml::kTag);
            if (paths.empty()) {
                *error = "folder holds no Core ML chunks (chunk1.mlmodelc, chunk2.mlmodelc, ...)";
                return nullptr;
            }
        }
        auto model = std::make_unique<QwenImageCoreMLModel>();
        // The denoiser is compute bound; CPU and GPU outruns the Neural Engine on Max and Ultra chips.
        const char* units = std::getenv("SD_COREML_COMPUTE_UNITS");
        if (units != nullptr && units[0] != '\0')
            model->compute_units = sd_coreml::compute_units_from_env();
        for (const std::string& chunk : paths) {
            NSURL* url = sd_coreml::compiled_model_url(chunk, qwen_coreml::kTag);
            if (url == nil) {
                *error = "could not compile " + chunk;
                return nullptr;
            }
            model->urls.push_back(url);
        }
        std::vector<std::map<std::string, MLModelDescription*>> listed(model->urls.size());
        for (size_t i = 0; i < model->urls.size(); ++i) {
            for (const sd_coreml::ModelFunction& f : sd_coreml::list_functions(model->urls[i]))
                listed[i][f.name] = f.description;
        }
        auto add_function = [&](const std::string& name, const std::vector<MLModelDescription*>& stages) {
            int layers = 0;
            if (!qwen_coreml::check_stages(stages, &layers, error)) {
                *error = "Core ML Qwen-Image-2.1 function '" + name + "': " + *error;
                return false;
            }
            qwen_coreml::Function f;
            f.name = name;
            if (!qwen_coreml::latent_size(stages, &f.latent_h, &f.latent_w, &f.any_size)) {
                *error = "Core ML Qwen-Image-2.1 model needs a [1, 64, h, w] 'latent' input";
                return false;
            }
            if (!qwen_coreml::prefix_bounds(stages, &f.prefix_min, &f.prefix_max, error)) {
                *error = "Core ML Qwen-Image-2.1 function '" + name + "': " + *error;
                return false;
            }
            if (model->layers != 0 && model->layers != layers) {
                *error = "Core ML Qwen-Image-2.1 functions take different numbers of layers";
                return false;
            }
            model->layers = layers;
            model->functions.push_back(f);
            return true;
        };
        if (!listed[0].empty()) {
            for (const auto& [name, description] : listed[0]) {
                std::vector<MLModelDescription*> stages;
                for (const auto& chunk : listed) {
                    auto it = chunk.find(name);
                    stages.push_back(it == chunk.end() ? nil : it->second);
                }
                if (!add_function(name, stages))
                    return nullptr;
            }
        } else {
            qwen_coreml::Function probe;
            if (!model->load(probe, error))
                return nullptr;
            std::vector<MLModelDescription*> stages;
            for (MLModel* stage in probe.stages)
                stages.push_back(stage.modelDescription);
            if (!add_function("", stages))
                return nullptr;
            model->functions.back().stages = probe.stages;
        }
        std::string sizes;
        for (const qwen_coreml::Function& f : model->functions)
            sizes += std::string(f.any_size ? " any up to " : " ") + std::to_string(f.latent_w * 16) + "x" +
                     std::to_string(f.latent_h * 16);
        LOG_INFO("%s: %zu chunk(s), %d layers, sizes:%s, compute units %s", qwen_coreml::kTag, model->urls.size(), model->layers,
                 sizes.c_str(), sd_coreml::compute_units_name(model->compute_units));
        return model.release();
    }
}

void qwen_image_coreml_close(QwenImageCoreMLModel* model) {
    delete model;
}

int qwen_image_coreml_layers(const QwenImageCoreMLModel* model) {
    return model ? model->layers : 0;
}

bool qwen_image_coreml_check_dims(const QwenImageCoreMLModel* model,
                                  int layers,
                                  int64_t hidden_size,
                                  int64_t head_dim,
                                  int64_t channels,
                                  std::string* error) {
    if (model == nullptr) {
        *error = "no Core ML model";
        return false;
    }
    if (model->layers != layers) {
        *error = "the Core ML model takes " + std::to_string(model->layers) + " layers of prefix K/V, the GGML model has " +
                 std::to_string(layers);
        return false;
    }
    using qwen_coreml::kChannels, qwen_coreml::kHeadDim, qwen_coreml::kHeads;
    if (hidden_size != kHeads * kHeadDim || head_dim != kHeadDim || channels != kChannels) {
        *error = "the Core ML model takes " + std::to_string(kHeads) + " heads of " + std::to_string(kHeadDim) +
                 " and " + std::to_string(kChannels) + " latent channels, the GGML model has hidden size " +
                 std::to_string(hidden_size) + ", head size " + std::to_string(head_dim) + " and " +
                 std::to_string(channels) + " channels";
        return false;
    }
    return true;
}

bool qwen_image_coreml_supports(const QwenImageCoreMLModel* model, int64_t latent_h, int64_t latent_w, int64_t prefix_length) {
    if (model == nullptr)
        return false;
    for (const qwen_coreml::Function& f : model->functions) {
        if (qwen_coreml::accepts(f, latent_h, latent_w, prefix_length))
            return true;
    }
    return false;
}

bool qwen_image_coreml_store_prefix(QwenImageCoreMLModel* model,
                                    const std::string& key,
                                    int64_t prefix_length,
                                    const std::function<bool(int layer, bool is_v, uint16_t* dst, size_t count)>& fill,
                                    std::string* error) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(model->mutex);
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [NSMutableDictionary dictionary];
        NSArray<NSNumber*>* k_shape = @[ @1, @(qwen_coreml::kHeads), @(prefix_length), @(qwen_coreml::kHeadDim) ];
        NSArray<NSNumber*>* v_shape = @[ @1, @(prefix_length), @(qwen_coreml::kHeads), @(qwen_coreml::kHeadDim) ];
        for (int layer = 0; layer < model->layers; ++layer) {
            for (bool is_v : {false, true}) {
                NSError* ns_error   = nil;
                MLMultiArray* array = [[MLMultiArray alloc] initWithShape:is_v ? v_shape : k_shape
                                                                 dataType:MLMultiArrayDataTypeFloat16
                                                                    error:&ns_error];
                if (array == nil) {
                    *error = ns_error ? ns_error.localizedDescription.UTF8String : "prefix allocation failed";
                    return false;
                }
                __block bool ok = true;
                [array getMutableBytesWithHandler:^(void* bytes, NSInteger size, NSArray<NSNumber*>*) {
                  ok = fill(layer, is_v, static_cast<uint16_t*>(bytes), static_cast<size_t>(size) / sizeof(uint16_t));
                }];
                if (!ok) {
                    *error = "could not read the cached prefix of layer " + std::to_string(layer);
                    return false;
                }
                NSString* name = [NSString stringWithFormat:@"prefix_%@_%d", is_v ? @"v" : @"k", layer];
                values[name]   = [MLFeatureValue featureValueWithMultiArray:array];
            }
        }
        model->prefixes[key] = {prefix_length, values};
        return true;
    }
}

bool qwen_image_coreml_has_prefix(QwenImageCoreMLModel* model, const std::string& key, int64_t prefix_length) {
    std::lock_guard<std::mutex> lock(model->mutex);
    auto it = model->prefixes.find(key);
    return it != model->prefixes.end() && it->second.length == prefix_length;
}

void qwen_image_coreml_drop_prefix(QwenImageCoreMLModel* model, const std::string& key) {
    std::lock_guard<std::mutex> lock(model->mutex);
    model->prefixes.erase(key);
}

size_t qwen_image_coreml_drop_prefixes(QwenImageCoreMLModel* model) {
    if (model == nullptr)
        return 0;
    std::lock_guard<std::mutex> lock(model->mutex);
    const size_t count = model->prefixes.size();
    model->prefixes.clear();
    return count;
}

bool qwen_image_coreml_predict(QwenImageCoreMLModel* model,
                               const std::string& prefix_key,
                               const float* latent,
                               int64_t latent_h,
                               int64_t latent_w,
                               float timestep,
                               const float* rope_cos,
                               const float* rope_sin,
                               float* output,
                               std::string* error) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(model->mutex);
        auto prefix = model->prefixes.find(prefix_key);
        if (prefix == model->prefixes.end()) {
            *error = "no cached prefix for " + prefix_key;
            return false;
        }
        qwen_coreml::Function* f = nullptr;
        for (qwen_coreml::Function& candidate : model->functions) {
            if (f == nullptr && qwen_coreml::accepts(candidate, latent_h, latent_w, prefix->second.length))
                f = &candidate;
        }
        if (f == nullptr) {
            *error = "no Core ML function for a " + std::to_string(latent_w * 16) + "x" + std::to_string(latent_h * 16) +
                     " image with a " + std::to_string(prefix->second.length) + "-token prefix";
            return false;
        }
        if (f->stages == nil && !model->load(*f, error))
            return false;

        const int64_t tokens                             = latent_h * latent_w;
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [prefix->second.values mutableCopy];
        MLMultiArray* z   = qwen_coreml::f32_array(latent, @[ @1, @(qwen_coreml::kChannels), @(latent_h), @(latent_w) ], error);
        MLMultiArray* t   = qwen_coreml::f32_array(&timestep, @[ @1 ], error);
        MLMultiArray* cos = qwen_coreml::f32_array(rope_cos, @[ @1, @1, @(tokens), @(qwen_coreml::kRopePairs) ], error);
        MLMultiArray* sin = qwen_coreml::f32_array(rope_sin, @[ @1, @1, @(tokens), @(qwen_coreml::kRopePairs) ], error);
        if (z == nil || t == nil || cos == nil || sin == nil)
            return false;
        values[@"latent"]    = [MLFeatureValue featureValueWithMultiArray:z];
        values[@"timesteps"] = [MLFeatureValue featureValueWithMultiArray:t];
        values[@"rope_cos"]  = [MLFeatureValue featureValueWithMultiArray:cos];
        values[@"rope_sin"]  = [MLFeatureValue featureValueWithMultiArray:sin];

        id<MLFeatureProvider> result = nil;
        for (NSUInteger i = 0; i < f->stages.count; ++i) {
            MLModel* stage = f->stages[i];
            NSMutableDictionary<NSString*, MLFeatureValue*>* feed = [NSMutableDictionary dictionary];
            for (NSString* name in stage.modelDescription.inputDescriptionsByName) {
                MLFeatureValue* value = values[name];
                if (value == nil) {
                    *error = std::string("chunk ") + std::to_string(i + 1) + " input is unavailable: " + name.UTF8String;
                    return false;
                }
                feed[name] = value;
            }
            NSError* ns_error                     = nil;
            MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&ns_error];
            result                                = provider ? [stage predictionFromFeatures:provider error:&ns_error] : nil;
            if (result == nil) {
                *error = "chunk " + std::to_string(i + 1) + ": " +
                         (ns_error ? ns_error.localizedDescription.UTF8String : "prediction failed");
                return false;
            }
            for (NSString* name in result.featureNames)
                values[name] = [result featureValueForName:name];
        }
        MLMultiArray* array = [result featureValueForName:@"output"].multiArrayValue;
        if (array == nil || !qwen_coreml::output_shape_ok(array, latent_h, latent_w) ||
            !sd_coreml::copy_output(array, qwen_coreml::kChannels * tokens, output, qwen_coreml::kTag)) {
            *error = "Core ML output must be [1, 64, " + std::to_string(latent_h) + ", " + std::to_string(latent_w) +
                     "] or [1, 64, " + std::to_string(tokens) + "]";
            return false;
        }
        return true;
    }
}
