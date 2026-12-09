#include <cmath>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"

static bool check_mask(const std::vector<float>& values, int64_t sequence) {
    for (int64_t index = 0; index < sequence * sequence; ++index) {
        const bool future = index % sequence > index / sequence;
        if (future ? (!std::isinf(values[index]) || values[index] >= 0) : values[index] != 0) {
            return false;
        }
    }
    return true;
}

static bool run_mask(ggml_backend_t backend, int64_t sequence) {
    constexpr size_t graph_nodes = 16;
    auto* ctx                    = ggml_init({graph_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false), nullptr, true});
    if (!ctx)
        return false;
    auto* one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(one, "ggml_runner_build_in_tensor:one");
    auto* result = ggml_ext_causal_mask(ctx, sequence);
    auto* graph  = ggml_new_graph_custom(ctx, graph_nodes, false);
    ggml_build_forward_expand(graph, result);
    auto* buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }
    const float value = 1.0f;
    ggml_backend_tensor_set(one, &value, 0, sizeof(value));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    std::vector<float> output(sequence * sequence);
    if (ok) {
        ggml_backend_tensor_get(result, output.data(), 0, ggml_nbytes(result));
        ok = check_mask(output, sequence);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    auto* backend = sd_backend_cpu_init();
    if (!backend)
        return 1;
    const bool ok = run_mask(backend, 1) && run_mask(backend, 5) && run_mask(backend, 128);
    ggml_backend_free(backend);
    return ok ? 0 : 2;
}
