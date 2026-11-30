// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu -O
// RUN: %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic -O
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s

#include <cstdint>
#include <iostream>

#include <sycl/sycl.hpp>

constexpr int depth = 14;

template <int Depth> std::uint32_t expand(std::uint32_t x) {
  if constexpr (Depth == 0)
    return x * 1664525u + 1013904223u;
  else
    return expand<Depth - 1>(x) + expand<Depth - 1>(x + 1u);
}

int main() {
  sycl::queue queue{sycl::property::queue::in_order{}};

  constexpr std::size_t global_size = 64;
  constexpr std::size_t local_size = 8;

  auto *output = sycl::malloc_shared<std::uint32_t>(global_size, queue);

  queue.parallel_for(
      sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
        const auto id = item.get_global_id(0);
        output[id] = expand<depth>(static_cast<std::uint32_t>(id));
      });
  queue.wait_and_throw();

  constexpr std::uint32_t leaves = 1u << depth;
  for (std::uint32_t i = 0; i < global_size; ++i) {
    const std::uint32_t expected = leaves * (i * 1664525u + 1013904223u) +
                                   1664525u * depth * (leaves / 2u);
    if (output[i] != expected) {
      std::cout << "FAILED: element " << i << ", got " << output[i]
                << ", expected " << expected << '\n';
      sycl::free(output, queue);
      return 1;
    }
  }

  sycl::free(output, queue);
  std::cout << "PASSED\n";
}

// CHECK: PASSED
