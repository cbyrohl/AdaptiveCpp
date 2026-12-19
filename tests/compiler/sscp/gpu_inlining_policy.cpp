// REQUIRES: cuda || hip
// RUN: %acpp %s -o %t --acpp-targets=generic -O3
// RUN: rm -rf %t.appdb
// RUN: rm -f %t.force.ll %t.llvm.ll %t.backend.ll %t.warm.ll
// RUN: env ACPP_APPDB_DIR=%t.appdb ACPP_JITOPT_PTX_INLINING_POLICY=force ACPP_JITOPT_AMDGPU_INLINING_POLICY=force ACPP_S2_DUMP_IR_JIT_OPTIMIZATIONS=%t.force.ll %t
// RUN: FileCheck %s --check-prefix=FORCE --implicit-check-not='@{{.*}}valueHelper' --input-file=%t.force.ll
// RUN: env ACPP_APPDB_DIR=%t.appdb ACPP_JITOPT_PTX_INLINING_POLICY=llvm ACPP_JITOPT_AMDGPU_INLINING_POLICY=llvm ACPP_S2_DUMP_IR_JIT_OPTIMIZATIONS=%t.llvm.ll ACPP_S2_DUMP_IR_BACKEND_FLAVORING=%t.backend.ll %t
// RUN: FileCheck %s --check-prefix=LLVM --implicit-check-not='@{{.*}}indexHelper' --input-file=%t.llvm.ll
// RUN: FileCheck %s --check-prefix=LLVM --input-file=%t.backend.ll
// RUN: env ACPP_APPDB_DIR=%t.appdb ACPP_JITOPT_PTX_INLINING_POLICY=llvm ACPP_JITOPT_AMDGPU_INLINING_POLICY=llvm ACPP_S2_DUMP_IR_JIT_OPTIMIZATIONS=%t.warm.ll %t
// RUN: test ! -e %t.warm.ll
//
// A shared cache must still compile the second variant. Inspect the IR before
// LLVM can independently choose to inline valueHelper. [AI-Codex]
// FORCE: stage: jit_optimizations
// LLVM: call {{.*}}@{{.*}}valueHelper

#include "common.hpp"

[[gnu::noinline]] static float valueHelper(float x) { return sycl::sqrt(x * x) * 3.0f + 1.0f; }

[[gnu::noinline]] static unsigned indexHelper(sycl::nd_item<1> item) {
  return item.get_global_linear_id();
}

int main() {
  auto q = get_queue();
  if (!q.get_device().is_gpu())
    return 1;
  auto *out = sycl::malloc_device<float>(8, q);
  q.parallel_for(sycl::nd_range<1>{8, 4}, [=](sycl::nd_item<1> item) {
     unsigned i = indexHelper(item);
     out[i] = valueHelper(i);
   }).wait_and_throw();

  float values[8];
  q.memcpy(values, out, sizeof(values)).wait_and_throw();
  sycl::free(out, q);
  for (unsigned i = 0; i < 8; ++i)
    if (values[i] != 3 * i + 1)
      return 1;
  return 0;
}
