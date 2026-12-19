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
#ifndef ACPP_INDIRECT_ACCESS_UTILS_HPP
#define ACPP_INDIRECT_ACCESS_UTILS_HPP

#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Type.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/Support/Casting.h>
#include <optional>

#include "LLVMUtils.hpp"

namespace hipsycl {
namespace compiler {
namespace utils {

// Check the optimized kernel and every reachable helper before inferring
// noalias. A pointer load may survive in a helper even if the entry point
// has no indirect accesses of its own. [AI-Codex]
inline bool IsFunctionFreeOfIndirectAccess(llvm::Function *F,
                                           std::optional<int> IgnoredLocalAS = 3,
                                           bool IgnoreAcppBuiltinGlobals = true) {

  auto IgnorePointer = [&](llvm::Value *V) {
    if(IgnoreAcppBuiltinGlobals) {
      if (auto *GV = llvm::dyn_cast<llvm::GlobalVariable>(V)) {
        if (llvmutils::starts_with(GV->getName(), "__acpp_sscp_") ||
            llvmutils::starts_with(GV->getName(), "__acpp_cbs_"))
          return true;
      }
    }
    if(IgnoredLocalAS.has_value()) {
      if(llvm::PointerType* PT = llvm::dyn_cast<llvm::PointerType>(V->getType())) {
        if(PT->getAddressSpace() == IgnoredLocalAS)
          return true;
      }
    }

    return false;
  };

  if (!F)
    return true;
  llvm::SmallSetVector<llvm::Function *, 8> Functions;
  Functions.insert(F);
  for (std::size_t Index = 0; Index < Functions.size(); ++Index) {
    for (auto &BB : *Functions[Index]) {
      for (auto &I : BB) {
        if (auto *ITP = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          if (!IgnorePointer(ITP))
            return false;
        } else if (auto *BI = llvm::dyn_cast<llvm::BitCastInst>(&I)) {
          if (BI->getType()->isPointerTy() && !BI->getSrcTy()->isPointerTy()) {
            if (!IgnorePointer(BI))
              return false;
          }
        } else if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (LI->getType()->isPointerTy()) {
            llvm::Value *Op = LI->getPointerOperand();
            if (!IgnorePointer(Op))
              return false;
          }
        } else if (auto *AI = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (AI->getType()->isPointerTy())
            return false;
        } else if (auto *CB = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (CB->getType()->isPointerTy())
            return false;
          auto *Callee = CB->getCalledFunction();
          if (!Callee)
            return false;
          if (!Callee->isDeclaration())
            Functions.insert(Callee);
        }
      }
    }
  }
  return true;
}
}
}
}

#endif
