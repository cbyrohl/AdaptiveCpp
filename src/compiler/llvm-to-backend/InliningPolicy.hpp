/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause
#ifndef ACPP_COMPILER_INLINING_POLICY_HPP
#define ACPP_COMPILER_INLINING_POLICY_HPP

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

namespace hipsycl::compiler::inlining {

using FunctionSet = llvm::SmallPtrSet<llvm::Function *, 32>;
using CallGraph = llvm::DenseMap<llvm::Function *, llvm::SmallVector<llvm::CallBase *, 4>>;

inline bool referencesGlobal(const llvm::Value &V) {
  if (llvm::isa<llvm::GlobalValue>(V))
    return true;
  if (const auto *C = llvm::dyn_cast<llvm::Constant>(&V))
    return llvm::any_of(C->operands(),
                        [](const llvm::Use &U) { return referencesGlobal(*U.get()); });
  return false;
}

inline bool isScalarMathBuiltin(llvm::StringRef Name) {
  return llvm::StringSwitch<bool>(Name)
      .Cases("__acpp_sscp_fma_f32", "__acpp_sscp_fma_f64", true)
      .Cases("__acpp_sscp_fabs_f32", "__acpp_sscp_fabs_f64", true)
      .Cases("__acpp_sscp_fmin_f32", "__acpp_sscp_fmin_f64", true)
      .Cases("__acpp_sscp_fmax_f32", "__acpp_sscp_fmax_f64", true)
      .Default(false);
}

// Keep transitive callers of work-item operations in the kernel. Only the
// host backend needs CBS splitter annotations and a graph for budgets. [AI-Codex]
template <class SplitterPredicate, class MathPredicate>
FunctionSet findRequiredFunctions(llvm::Module &M, SplitterPredicate IsSplitter,
                                  MathPredicate IsScalarMath, CallGraph *Calls = nullptr) {
  llvm::DenseMap<llvm::Function *, llvm::SmallVector<llvm::Function *, 4>> Callers;
  FunctionSet Required;
  llvm::SmallVector<llvm::Function *, 32> Pending;

  for (auto &F : M) {
    if (F.isDeclaration())
      continue;
    bool NeedsFlattening = F.isConvergent() || F.hasPersonalityFn() || IsSplitter(&F);
    for (auto &BB : F) {
      for (auto &I : BB) {
        auto *Call = llvm::dyn_cast<llvm::CallBase>(&I);
        if (Call) {
          auto *Callee = Call->getCalledFunction();
          if (!Callee || Call->isConvergent() || IsSplitter(Callee) ||
              (Callee->isDeclaration() && !Callee->isIntrinsic() &&
               !IsScalarMath(Callee->getName()))) {
            NeedsFlattening = true;
          }
          if (Callee && !Callee->isDeclaration()) {
            if (Calls)
              (*Calls)[&F].push_back(Call);
            Callers[Callee].push_back(&F);
          }
        }
        // Global references may carry work-group state.
        NeedsFlattening |= llvm::any_of(I.operands(), [&](const llvm::Use &U) {
          return (!Call || !Call->isCallee(&U)) && referencesGlobal(*U.get());
        });
      }
    }
    if (NeedsFlattening) {
      Required.insert(&F);
      Pending.push_back(&F);
    }
  }

  while (!Pending.empty()) {
    for (auto *Caller : Callers[Pending.pop_back_val()])
      if (Required.insert(Caller).second)
        Pending.push_back(Caller);
  }
  return Required;
}

} // namespace hipsycl::compiler::inlining

#endif
