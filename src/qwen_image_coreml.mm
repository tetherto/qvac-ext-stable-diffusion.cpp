#if !__has_feature(objc_arc)
#error "qwen_image_coreml.mm requires Objective-C ARC"
#endif

#include "qwen_image_coreml.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "coreml_utils.h"

namespace {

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
                *h         = static_cast<int64_t>(rh.location + rh.length);
                *w         = static_cast<int64_t>(rw.location + rw.length);
            } else {
                *any_size = false;
                *h        = shape[2];
                *w        = shape[3];
            }
            return true;
        }
        return false;
    }

    bool accepts(const Function& f, int64_t h, int64_t w) {
        return f.any_size ? h <= f.latent_h && w <= f.latent_w : h == f.latent_h && w == f.latent_w;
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

}  // namespace

struct QwenImageCoreMLModel {
    std::vector<NSURL*> urls;
    MLComputeUnits compute_units = MLComputeUnitsCPUAndGPU;
    std::vector<Function> functions;
    int layers = 0;
    struct Prefix {
        int64_t length = 0;
        NSDictionary<NSString*, MLFeatureValue*>* __strong values = nil;
    };
    std::map<std::string, Prefix> prefixes;
    std::mutex mutex;

    bool load(Function& f, std::string* error) {
        MLModelConfiguration* config = sd_coreml::model_config(compute_units, f.name, kTag);
        if (config == nil) {
            *error = "multifunction models need macOS 15";
            return false;
        }
        for (Function& other : functions)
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
        LOG_INFO("%s: loaded %s on %s in %.2f s", kTag, f.name.empty() ? "the model" : f.name.c_str(),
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
            paths = sd_coreml::find_chunks(path, kTag);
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
            NSURL* url = sd_coreml::compiled_model_url(chunk, kTag);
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
            if (!check_stages(stages, &layers, error)) {
                *error = "Core ML Qwen-Image-2.1 function '" + name + "': " + *error;
                return false;
            }
            Function f;
            f.name = name;
            if (!latent_size(stages, &f.latent_h, &f.latent_w, &f.any_size)) {
                *error = "Core ML Qwen-Image-2.1 model needs a [1, 64, h, w] 'latent' input";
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
            Function probe;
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
        for (const Function& f : model->functions)
            sizes += std::string(f.any_size ? " any up to " : " ") + std::to_string(f.latent_w * 16) + "x" +
                     std::to_string(f.latent_h * 16);
        LOG_INFO("%s: %zu chunk(s), %d layers, sizes:%s, compute units %s", kTag, model->urls.size(), model->layers,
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

bool qwen_image_coreml_supports(const QwenImageCoreMLModel* model, int64_t latent_h, int64_t latent_w) {
    if (model == nullptr)
        return false;
    for (const Function& f : model->functions) {
        if (accepts(f, latent_h, latent_w))
            return true;
    }
    return false;
}

bool qwen_image_coreml_store_prefix(QwenImageCoreMLModel* model,
                                    const std::string& key,
                                    int64_t prefix_length,
                                    const std::function<bool(int layer, bool is_v, uint16_t* dst)>& fill,
                                    std::string* error) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(model->mutex);
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [NSMutableDictionary dictionary];
        NSArray<NSNumber*>* k_shape = @[ @1, @(kHeads), @(prefix_length), @(kHeadDim) ];
        NSArray<NSNumber*>* v_shape = @[ @1, @(prefix_length), @(kHeads), @(kHeadDim) ];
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
                [array getMutableBytesWithHandler:^(void* bytes, NSInteger, NSArray<NSNumber*>*) {
                  ok = fill(layer, is_v, static_cast<uint16_t*>(bytes));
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

bool qwen_image_coreml_has_prefix(const QwenImageCoreMLModel* model, const std::string& key, int64_t prefix_length) {
    auto it = model->prefixes.find(key);
    return it != model->prefixes.end() && it->second.length == prefix_length;
}

void qwen_image_coreml_drop_prefix(QwenImageCoreMLModel* model, const std::string& key) {
    std::lock_guard<std::mutex> lock(model->mutex);
    model->prefixes.erase(key);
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
        Function* f = nullptr;
        for (Function& candidate : model->functions) {
            if (f == nullptr && accepts(candidate, latent_h, latent_w))
                f = &candidate;
        }
        if (f == nullptr) {
            *error = "no Core ML function for a " + std::to_string(latent_w * 16) + "x" + std::to_string(latent_h * 16) + " image";
            return false;
        }
        if (f->stages == nil && !model->load(*f, error))
            return false;

        const int64_t tokens                             = latent_h * latent_w;
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [prefix->second.values mutableCopy];
        MLMultiArray* z   = f32_array(latent, @[ @1, @(kChannels), @(latent_h), @(latent_w) ], error);
        MLMultiArray* t   = f32_array(&timestep, @[ @1 ], error);
        MLMultiArray* cos = f32_array(rope_cos, @[ @1, @1, @(tokens), @(kRopePairs) ], error);
        MLMultiArray* sin = f32_array(rope_sin, @[ @1, @1, @(tokens), @(kRopePairs) ], error);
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
        if (array == nil || !sd_coreml::copy_output(array, kChannels * tokens, output, kTag)) {
            *error = "Core ML output must hold [1, 64, h, w] values";
            return false;
        }
        return true;
    }
}
