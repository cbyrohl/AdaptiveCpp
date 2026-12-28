// REQUIRES: system-linux
// Stable IDs let a relocated executable reuse its JIT cache. [AI-Codex/GPT-6]
// RUN: rm -rf %t.db %t.other %t.a %t.b
// RUN: mkdir -p %t.a %t.b
// RUN: %acpp %s -o %t.a/viewer --acpp-targets=generic -O2
// RUN: cp %t.a/viewer %t.b/viewer
// RUN: env ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=%t.db ACPP_APPDB_APP_ID=demo/v1 ACPP_S2_DUMP_IR_FINAL=%t.a/first.ll %t.a/viewer
// RUN: test -s %t.a/first.ll
// RUN: env ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=%t.db ACPP_APPDB_APP_ID=demo/v1 ACPP_S2_DUMP_IR_FINAL=%t.b/warm.ll %t.b/viewer
// RUN: test ! -e %t.b/warm.ll
// RUN: env ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=%t.db ACPP_APPDB_APP_ID=demo/v2 ACPP_S2_DUMP_IR_FINAL=%t.b/new.ll %t.b/viewer
// RUN: test -s %t.b/new.ll
// RUN: env ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=%t.other ACPP_APPDB_APP_ID=demo/v1 ACPP_S2_DUMP_IR_FINAL=%t.b/other.ll %t.b/viewer
// RUN: test -s %t.b/other.ll
// RUN: env ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=%t.db ACPP_S2_DUMP_IR_FINAL=%t.a/default.ll %t.a/viewer
// RUN: test -s %t.a/default.ll
// RUN: env ACPP_VISIBILITY_MASK=omp ACPP_APPDB_DIR=%t.db ACPP_APPDB_APP_ID= ACPP_S2_DUMP_IR_FINAL=%t.b/default.ll %t.b/viewer
// RUN: test -s %t.b/default.ll

#include <sycl/sycl.hpp>

int main() {
  sycl::queue q;
  auto *result = sycl::malloc_shared<int>(1, q);
  *result = 0;
  q.single_task([=] { *result = 42; }).wait_and_throw();
  const bool ok = *result == 42;
  sycl::free(result, q);
  return ok ? 0 : 1;
}
