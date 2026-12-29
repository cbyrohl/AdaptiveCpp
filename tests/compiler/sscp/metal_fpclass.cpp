// REQUIRES: metal
// RUN: %acpp %s --acpp-targets=generic -O3 -o %t
// RUN: %t
//
// Exercise llvm.is.fpclass.f32 with runtime inputs, including the positive
// subnormal mask (0x080) that previously reached Metal verbatim.
// [AI-Codex/GPT-6]

#include <cstdint>
#include <cstring>
#include <iostream>
#include <sycl/sycl.hpp>

int main() {
  // Supply IEEE binary32 encodings so the host cannot flush subnormals or
  // quiet a signaling NaN before the kernel sees it.
  constexpr struct {
    std::uint32_t bits;
    unsigned mask;
  } cases[] = {
      {0x7f800001, 0x001}, {0xff800001, 0x001}, // signaling NaNs
      {0x7fc00000, 0x002}, {0xffc00000, 0x002}, // quiet NaNs
      {0xff800000, 0x004}, {0x7f800000, 0x200}, // infinities
      {0xff7fffff, 0x008}, {0x7f7fffff, 0x100}, // largest normals
      {0x80800000, 0x008}, {0x00800000, 0x100}, // smallest normals
      {0x807fffff, 0x010}, {0x007fffff, 0x080}, // largest subnormals
      {0x80000001, 0x010}, {0x00000001, 0x080}, // smallest subnormals
      {0x80000000, 0x020}, {0x00000000, 0x040}, // signed zeros
  };
  constexpr size_t count = sizeof(cases) / sizeof(cases[0]);

  sycl::queue q;
  if (q.get_device().get_backend() != sycl::backend::metal)
    return 1;

  auto *input = sycl::malloc_shared<float>(count, q);
  auto *output = sycl::malloc_shared<unsigned>(count, q);
  for (size_t i = 0; i < count; ++i)
    std::memcpy(&input[i], &cases[i].bits, sizeof(float));

  q.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> i) {
     const float x = input[i[0]];
     output[i[0]] = (__builtin_isfpclass(x, 0x001) << 0) |
                    (__builtin_isfpclass(x, 0x002) << 1) |
                    (__builtin_isfpclass(x, 0x004) << 2) |
                    (__builtin_isfpclass(x, 0x008) << 3) |
                    (__builtin_isfpclass(x, 0x010) << 4) |
                    (__builtin_isfpclass(x, 0x020) << 5) |
                    (__builtin_isfpclass(x, 0x040) << 6) |
                    (__builtin_isfpclass(x, 0x080) << 7) |
                    (__builtin_isfpclass(x, 0x100) << 8) |
                    (__builtin_isfpclass(x, 0x200) << 9) |
                    (__builtin_isfpclass(x, 0x093) << 10);
   }).wait_and_throw();

  int status = 0;
  for (size_t i = 0; i < count; ++i) {
    // Also check a combined mask for either kind of NaN or either subnormal.
    const unsigned expected =
        cases[i].mask | ((cases[i].mask & 0x093) ? 0x400 : 0);
    if (output[i] != expected) {
      std::cerr << std::hex << "input " << cases[i].bits << ": expected "
                << expected << ", got " << output[i] << '\n';
      status = 1;
    }
  }
  sycl::free(input, q);
  sycl::free(output, q);
  return status;
}
