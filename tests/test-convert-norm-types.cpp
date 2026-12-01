#include "ggml.h"
#include "gguf.h"
#include "stable-diffusion.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

    constexpr int64_t CHANNELS          = 64;
    constexpr float FILL_VALUE          = 0.5f;
    constexpr size_t TENSOR_CONTEXT_MEM = 1024 * 1024;

    struct TensorCase {
        std::string name;
        std::vector<int64_t> shape;
        ggml_type expected_type;
    };

    const std::vector<TensorCase>& tensor_cases() {
        static const std::vector<TensorCase> cases = {
            {"model.diffusion_model.input_blocks.1.0.in_layers.0.weight", {CHANNELS}, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.0.in_layers.0.bias", {CHANNELS}, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.1.transformer_blocks.0.norm1.weight", {CHANNELS}, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.1.norm.weight", {CHANNELS, 1}, GGML_TYPE_F32},
            {"model.diffusion_model.out.0.weight", {CHANNELS}, GGML_TYPE_F32},
            {"model.diffusion_model.input_blocks.1.1.proj_in.weight", {CHANNELS, CHANNELS}, GGML_TYPE_Q4_0},
        };
        return cases;
    }

    void fill_tensor(ggml_tensor* tensor) {
        float* data           = static_cast<float*>(tensor->data);
        const int64_t n_items = ggml_nelements(tensor);
        for (int64_t i = 0; i < n_items; ++i) {
            data[i] = FILL_VALUE;
        }
    }

    ggml_tensor* new_tensor(ggml_context* ctx, const TensorCase& tensor_case) {
        const std::vector<int64_t>& shape = tensor_case.shape;
        ggml_tensor* tensor               = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(shape.size()), shape.data());
        ggml_set_name(tensor, tensor_case.name.c_str());
        fill_tensor(tensor);
        return tensor;
    }

    void add_tensors(ggml_context* ctx, gguf_context* gguf) {
        for (const TensorCase& tensor_case : tensor_cases()) {
            gguf_add_tensor(gguf, new_tensor(ctx, tensor_case));
        }
    }

    void write_input_model(const std::filesystem::path& path) {
        ggml_init_params params = {TENSOR_CONTEXT_MEM, nullptr, false};
        ggml_context* ctx       = ggml_init(params);
        GGML_ASSERT(ctx != nullptr);
        gguf_context* gguf = gguf_init_empty();
        add_tensors(ctx, gguf);
        GGML_ASSERT(gguf_write_to_file(gguf, path.string().c_str(), false));
        gguf_free(gguf);
        ggml_free(ctx);
    }

    ggml_type tensor_type_in_file(gguf_context* gguf, const std::string& name) {
        const int64_t tensor_id = gguf_find_tensor(gguf, name.c_str());
        GGML_ASSERT(tensor_id >= 0);
        return gguf_get_tensor_type(gguf, tensor_id);
    }

    int count_wrong_types(gguf_context* gguf) {
        int wrong_types = 0;
        for (const TensorCase& tensor_case : tensor_cases()) {
            const ggml_type actual_type = tensor_type_in_file(gguf, tensor_case.name);
            if (actual_type != tensor_case.expected_type) {
                fprintf(stderr, "%s: expected %s, got %s\n", tensor_case.name.c_str(),
                        ggml_type_name(tensor_case.expected_type), ggml_type_name(actual_type));
                ++wrong_types;
            }
        }
        return wrong_types;
    }

    int check_output_model(const std::filesystem::path& path) {
        gguf_init_params params = {true, nullptr};
        gguf_context* gguf      = gguf_init_from_file(path.string().c_str(), params);
        GGML_ASSERT(gguf != nullptr);
        const int wrong_types = count_wrong_types(gguf);
        gguf_free(gguf);
        return wrong_types;
    }

}  // namespace

int main() {
    const std::filesystem::path directory   = std::filesystem::temp_directory_path();
    const std::filesystem::path input_path  = directory / "stable-diffusion-convert-norm-types-in.gguf";
    const std::filesystem::path output_path = directory / "stable-diffusion-convert-norm-types-out.gguf";

    write_input_model(input_path);
    const bool converted = convert(input_path.string().c_str(), nullptr, output_path.string().c_str(),
                                   SD_TYPE_Q4_0, "", false);
    GGML_ASSERT(converted);
    const int wrong_types = check_output_model(output_path);

    std::filesystem::remove(input_path);
    std::filesystem::remove(output_path);
    return wrong_types == 0 ? 0 : 1;
}
