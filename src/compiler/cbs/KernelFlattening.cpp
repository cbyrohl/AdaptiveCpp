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
#include "hipSYCL/compiler/cbs/KernelFlattening.hpp"

#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/compiler/cbs/IRUtils.hpp"
#include "hipSYCL/compiler/cbs/SplitterAnnotationAnalysis.hpp"
#include "hipSYCL/compiler/llvm-to-backend/GlobalInliningAttributorPass.hpp"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Transforms/Utils/Cloning.h>

namespace {
using namespace hipsycl::compiler;

//! Inline all direct calls in \p F, including the calls exposed by inlining.
//!
//! Each call site is visited once: after inlining, only the call sites cloned
//! from the callee body are queued. Restarting the scan at the function entry
//! after every inlining is quadratic in the size of the flattened kernel.
//! The LIFO worklist preserves the previous depth-first, layout-order inlining
//! sequence: inlined blocks follow the split point, so their calls precede all
//! remaining calls in the scan order of the restarting implementation.
//!
//! \returns whether any call was inlined.
bool inlineCallsOnce(llvm::Function &F) {
  // WeakVH nulls a handle if its call is deleted, without following RAUW.
  llvm::SmallVector<llvm::WeakVH, 64> Worklist;
  const auto PushReversed = [&Worklist](auto &&Calls) {
    for (llvm::CallBase *CallI : llvm::reverse(Calls))
      Worklist.emplace_back(CallI);
  };

  llvm::SmallVector<llvm::CallBase *, 64> InitialCalls;
  for (auto &I : llvm::instructions(F))
    if (auto *CallI = llvm::dyn_cast<llvm::CallBase>(&I))
      InitialCalls.push_back(CallI);
  PushReversed(InitialCalls);

  bool Changed = false;
  while (!Worklist.empty()) {
    auto *CallI = llvm::dyn_cast_or_null<llvm::CallBase>(Worklist.pop_back_val());
    if (!CallI)
      continue;
    auto *Callee = CallI->getCalledFunction();
    if (!Callee || Callee->hasFnAttribute(HostSkipForcedInliningAttr) ||
        CallI->getAttributes().hasFnAttr(HostSkipForcedInliningAttr))
      continue;

    llvm::InlineFunctionInfo IFI;
    if (!hipsycl::compiler::utils::checkedInlineFunction(CallI, "[KernelFlattening]",
                                                         HIPSYCL_DEBUG_LEVEL_INFO, IFI))
      continue;

    Changed = true;
    PushReversed(IFI.InlinedCallSites);
  }

  return Changed;
}

//! Inline calls until no direct call in \p F can be inlined.
//!
//! Inlining can turn an indirect call that was already visited into a direct
//! call, e.g. when its callee is the return value of a later inlined call.
//! Repeat the worklist pass until it inlines nothing, which is the termination
//! condition of the restarting implementation. Usually the second pass only
//! confirms that nothing is left.
//!
//! \pre all contained functions are non recursive!
// todo: have a recursive-ness termination
bool inlineCallsInFunction(llvm::Function &F) {
  bool Changed = false;
  while (inlineCallsOnce(F))
    Changed = true;
  return Changed;
}
} // namespace

void hipsycl::compiler::KernelFlatteningPassLegacy::getAnalysisUsage(
    llvm::AnalysisUsage &AU) const {
  AU.addRequired<SplitterAnnotationAnalysisLegacy>();
  AU.addPreserved<SplitterAnnotationAnalysisLegacy>();
}

bool hipsycl::compiler::KernelFlatteningPassLegacy::runOnFunction(llvm::Function &F) {
  auto &SAA = getAnalysis<SplitterAnnotationAnalysisLegacy>().getAnnotationInfo();

  if (!SAA.isKernelFunc(&F))
    return false;

  return inlineCallsInFunction(F);
}

llvm::PreservedAnalyses
hipsycl::compiler::KernelFlatteningPass::run(llvm::Function &F, llvm::FunctionAnalysisManager &AM) {
  const auto &MAMProxy = AM.getResult<llvm::ModuleAnalysisManagerFunctionProxy>(F);
  const auto *SAA = MAMProxy.getCachedResult<SplitterAnnotationAnalysis>(*F.getParent());
  if (!SAA) {
    llvm::errs() << "SplitterAnnotationAnalysis not cached.\n";
    return llvm::PreservedAnalyses::all();
  }
  if (!SAA->isKernelFunc(&F))
    return llvm::PreservedAnalyses::all();

  if (!inlineCallsInFunction(F))
    return llvm::PreservedAnalyses::all();

  llvm::PreservedAnalyses PA;
  PA.preserve<SplitterAnnotationAnalysis>();
  return PA;
}

char hipsycl::compiler::KernelFlatteningPassLegacy::ID = 0;
