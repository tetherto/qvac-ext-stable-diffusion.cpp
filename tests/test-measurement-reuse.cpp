#include <iostream>
#include <stdexcept>
#include <string>

#include "core/ggml_extend.hpp"

namespace measurement_reuse_test {
    constexpr int GRAPH_NODES            = 32;
    constexpr int THREADS                = 1;
    constexpr int64_t INPUT_SIZE         = 5;
    constexpr float GAIN                 = 2.f;
    constexpr size_t OWN_CONTEXT_TENSORS = 1;

    void expect(bool condition, const std::string& message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    struct PreallocatedInput {
        ggml_context* ctx = ggml_init({OWN_CONTEXT_TENSORS * ggml_tensor_overhead(), nullptr, true});
        ggml_tensor* tensor;
        ggml_backend_buffer_t buffer;

        explicit PreallocatedInput(ggml_backend_t backend) {
            tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, INPUT_SIZE);
            ggml_set_input(tensor);
            buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            expect(buffer != nullptr && tensor->data != nullptr, "the input must be allocated ahead of the graph");
        }
        ~PreallocatedInput() {
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    };

    struct InputRunner : public GGMLRunner {
        PreallocatedInput preallocated;

        explicit InputRunner(ggml_backend_t backend)
            : GGMLRunner(backend), preallocated(backend) {}

        std::string get_desc() override {
            return "measurement reuse test";
        }

        bool run(bool with_preallocated_input) {
            const sd::Tensor<float> workspace_input = sd::zeros<float>({INPUT_SIZE});
            auto get_graph = [&]() {
                ggml_cgraph* graph = new_graph_custom(GRAPH_NODES);
                ggml_tensor* input = with_preallocated_input ? preallocated.tensor : make_input(workspace_input);
                ggml_build_forward_expand(graph, ggml_scale(compute_ctx, input, GAIN));
                return graph;
            };
            compute(get_graph, THREADS, false, true);
            return last_compute_status() == GGML_STATUS_SUCCESS;
        }
    };

    void expect_measurements(InputRunner& runner, bool with_preallocated_input, size_t expected, const std::string& message) {
        expect(runner.run(with_preallocated_input), "the run must succeed");
        expect(runner.full_graph_measurement_count() == expected, message);
    }

    void test_measurement_follows_the_input_allocation(ggml_backend_t backend) {
        InputRunner runner(backend);
        expect_measurements(runner, false, 1, "the first run must measure its graph");
        expect_measurements(runner, false, 1, "an unchanged graph must reuse its measurement");
        expect_measurements(runner, true, 2, "a preallocated input must be measured again");
        expect_measurements(runner, true, 2, "an unchanged preallocated input must reuse its measurement");
        expect_measurements(runner, false, 3, "an input that needs the workspace again must be measured again");
    }

    void run_tests() {
        ggml_backend_t backend = sd_backend_cpu_init();
        expect(backend != nullptr, "the CPU backend must initialize");
        test_measurement_follows_the_input_allocation(backend);
        ggml_backend_free(backend);
    }
}

int main() {
    try {
        measurement_reuse_test::run_tests();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
    std::cout << "test-measurement-reuse: ok" << std::endl;
    return 0;
}
