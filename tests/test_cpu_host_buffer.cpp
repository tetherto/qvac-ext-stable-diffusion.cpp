#include <array>
#include <cstring>

#include "core/ggml_extend_backend.h"

int main() {
    constexpr size_t element_count                       = 4;
    alignas(64) std::array<float, element_count> storage = {1.0f, -2.0f, 0.0f, 4.0f};
    const auto expected                                  = storage;
    ggml_backend_buffer_t buffer                         = sd_backend_cpu_buffer_from_ptr(storage.data(), sizeof(storage));
    if (!buffer) {
        return 1;
    }
    const bool matches = ggml_backend_buffer_get_base(buffer) == storage.data() &&
                         ggml_backend_buffer_get_size(buffer) == sizeof(storage) &&
                         ggml_backend_buffer_is_host(buffer);
    ggml_backend_buffer_free(buffer);
    return matches && std::memcmp(storage.data(), expected.data(), sizeof(storage)) == 0 ? 0 : 2;
}
