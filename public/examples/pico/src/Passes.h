// The stages of the compiler, as functions the tools call.
#pragma once

#include "Ast.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"

namespace pico {

mlir::OwningOpRef<mlir::ModuleOp> generateIR(const Program &program,
                                             mlir::MLIRContext *context);

// pico -> linalg on tensors.
std::unique_ptr<mlir::Pass> createLowerToLinalgPass();

// Where to stop: each stage includes the ones before it.
enum class Stage { Pico, Optimized, Linalg, Fused, Buffers, Loops, LLVM };
void buildPipeline(mlir::OpPassManager &pm, Stage last);

// Everything a context must know about before it can run the pipeline.
void registerDialects(mlir::DialectRegistry &registry);

} // namespace pico
