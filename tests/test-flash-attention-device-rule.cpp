#include "core/probe/flash_attn.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

    struct RuleCase {
        const char* registry_name;
        const char* description;
        const char* expected_rule;
    };

    const std::vector<RuleCase>& rule_cases() {
        static const std::vector<RuleCase> cases = {
            {"OpenCL", "QUALCOMM Adreno(TM) 830", "OpenCL Adreno"},
            {"OpenCL", "QUALCOMM Adreno(TM) 840", "OpenCL Adreno"},
            {"OpenCL", "Intel(R) Arc(TM) A770 Graphics", nullptr},
            {"Vulkan", "NVIDIA GeForce RTX 4090", "Vulkan NVIDIA RTX"},
            {"Vulkan", "NVIDIA GeForce GTX 1080", nullptr},
            {"Vulkan", "Adreno (TM) 830", nullptr},
            {"CUDA", "NVIDIA GeForce RTX 4090", nullptr},
            {"OpenCL", nullptr, nullptr},
            {nullptr, "QUALCOMM Adreno(TM) 830", nullptr},
        };
        return cases;
    }

    const char* printable(const char* text) {
        return text == nullptr ? "(null)" : text;
    }

    bool same_rule(const char* actual, const char* expected) {
        if (actual == nullptr || expected == nullptr) {
            return actual == expected;
        }
        return std::strcmp(actual, expected) == 0;
    }

    int count_failures() {
        int failures = 0;
        for (const RuleCase& rule_case : rule_cases()) {
            const char* actual = sd_flash_attention_device_rule(rule_case.registry_name, rule_case.description);
            if (!same_rule(actual, rule_case.expected_rule)) {
                fprintf(stderr, "%s / %s: expected %s, got %s\n", printable(rule_case.registry_name),
                        printable(rule_case.description), printable(rule_case.expected_rule), printable(actual));
                ++failures;
            }
        }
        return failures;
    }

}  // namespace

int main() {
    return count_failures() == 0 ? 0 : 1;
}
