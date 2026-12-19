// REQUIRES: cuda || hip
// RUN: %acpp %s -o %t --acpp-targets=generic -O3
// RUN: rm -rf %t.appdb
// RUN: rm -f %t.final.ll
// RUN: env ACPP_APPDB_DIR=%t.appdb ACPP_ALLOCATION_TRACKING=1 ACPP_JITOPT_PTX_INLINING_POLICY=llvm ACPP_JITOPT_AMDGPU_INLINING_POLICY=llvm ACPP_S2_DUMP_IR_FINAL=%t.final.ll %t
// RUN: FileCheck %s --input-file=%t.final.ll
//
// The two kernel arguments are distinct allocations, but the helper reads
// through a pointer to the output. Keep the call in the optimized IR. [AI-Codex]
// CHECK-LABEL: define {{.*}}__acpp_sscp_kernel
// CHECK-NOT: noalias
// CHECK-SAME: {
// CHECK: call {{.*}}@{{.*}}readIndirect

#include "common.hpp"

[[clang::annotate("acpp_no_s1_device_inline")]]
static unsigned readIndirect(unsigned *volatile *p) {
  return **p;
}

int main() {
  auto q = get_queue();
  if (!q.get_device().is_gpu())
    return 1;
  auto *output = sycl::malloc_device<unsigned>(1, q);
  auto **table = sycl::malloc_device<unsigned *>(1, q);
  q.memcpy(table, &output, sizeof(output)).wait_and_throw();
  q.single_task([=]() {
     *output = 41;
     *output = readIndirect(table) + 1;
   }).wait_and_throw();
  unsigned result = 0;
  q.memcpy(&result, output, sizeof(result)).wait_and_throw();
  sycl::free(table, q);
  sycl::free(output, q);
  return result == 42 ? 0 : 1;
}
