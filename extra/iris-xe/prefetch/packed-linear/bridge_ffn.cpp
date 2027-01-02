#include <sycl/sycl.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ex = sycl::ext::oneapi::experimental;
struct Decoder {
    sycl::context context;
    sycl::device device;
    sycl::kernel kernel;
};

extern "C" const char* decode_ffn(sycl::queue* queue, const std::byte* image, size_t bytes,
                                  const uint8_t* packed, float* dense, size_t count, int bits) {
    static thread_local std::optional<Decoder> decoder;
    static thread_local std::string error;
    try {
        if (!queue->is_in_order()) throw std::runtime_error("Requires an in-order XPU stream");
        if (!decoder || decoder->context != queue->get_context() || decoder->device != queue->get_device()) {
            auto source = ex::create_kernel_bundle_from_source(queue->get_context(), ex::source_language::spirv,
                                                                std::vector<std::byte>(image, image+bytes));
            auto program = ex::build(source, {queue->get_device()});
            decoder.emplace(Decoder{queue->get_context(), queue->get_device(), program.ext_oneapi_get_kernel("decode_ffn")});
        }
        queue->submit([&](sycl::handler& handler) {
            handler.set_args(packed, dense, bits);
            handler.parallel_for(sycl::nd_range<1>{{count}, {64}}, decoder->kernel);
        });
        return nullptr;
    } catch (const std::exception& e) {
        error = e.what();
        return error.c_str();
    }
}
