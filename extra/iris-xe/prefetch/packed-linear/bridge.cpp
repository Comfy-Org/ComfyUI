// Submit to the same in-order SYCL queue used by PyTorch.
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ex = sycl::ext::oneapi::experimental;
struct Kernels {
    sycl::context context;
    sycl::device device;
    sycl::kernel decode;
    sycl::kernel direct;
};
static thread_local std::optional<Kernels> kernels;
static thread_local std::string error;

extern "C" const char* iris_init(sycl::queue* queue, const std::byte* data, size_t length) {
    try {
        if (!queue->is_in_order()) throw std::runtime_error("requires an in-order XPU stream");
        if (kernels && kernels->context == queue->get_context() && kernels->device == queue->get_device())
            return nullptr;
        auto source = ex::create_kernel_bundle_from_source(queue->get_context(), ex::source_language::spirv,
                                                            std::vector<std::byte>(data, data + length));
        auto executable = ex::build(source, {queue->get_device()});
        kernels.emplace(Kernels{queue->get_context(), queue->get_device(),
            executable.ext_oneapi_get_kernel("decode_q5"), executable.ext_oneapi_get_kernel("linear_q5")});
        return nullptr;
    } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}

extern "C" const char* iris_decode(sycl::queue* queue, const uint8_t* packed, float* out, int count) {
    try {
        queue->submit([&](sycl::handler& h) {
            h.set_args(packed, out);
            h.parallel_for(sycl::nd_range<1>{sycl::range<1>(count), sycl::range<1>(64)}, kernels->decode);
        });
        return nullptr;
    } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}

extern "C" const char* iris_linear(sycl::queue* queue, const float* x, const uint8_t* packed,
                                  const float* bias, float* out, int rows, int n, int k, int has_bias) {
    try {
        queue->submit([&](sycl::handler& h) {
            h.set_args(x, packed, bias, out, rows, n, k, has_bias);
            // The OpenCL work-group (16,8) computes 32 sample rows by 32 output columns.
            h.parallel_for(sycl::nd_range<2>{{size_t((rows + 31) / 32) * 8, size_t((n + 31) / 32) * 16},
                                              {8, 16}}, kernels->direct);
        });
        return nullptr;
    } catch (const std::exception& e) { error = e.what(); return error.c_str(); }
}
