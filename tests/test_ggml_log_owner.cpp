#include "core/util.h"

static void host_log(ggml_log_level, const char*, void*) {}

int main() {
    ggml_log_callback original;
    void* original_data = nullptr;
    ggml_log_get(&original, &original_data);
    int host_data = 1;
    ggml_log_set(host_log, &host_data);
    sd_init_ggml_logging();
    ggml_log_callback actual;
    void* actual_data = nullptr;
    ggml_log_get(&actual, &actual_data);
#if SD_FORWARD_GGML_LOG
    const bool ok = actual == sd_ggml_log_callback && actual_data == nullptr;
#else
    const bool ok = actual == host_log && actual_data == &host_data;
#endif
    ggml_log_set(original, original_data);
    return ok ? 0 : 1;
}
