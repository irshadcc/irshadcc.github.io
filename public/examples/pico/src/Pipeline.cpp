// The order of the passes, from the pico dialect to the LLVM dialect.
#include "Passes.h"
#include "PicoDialect.h"

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

void pico::registerDialects(DialectRegistry &registry) {
  registry.insert<PicoDialect>();
  registerAllDialects(registry);
  registerAllExtensions(registry);
}

void pico::buildPipeline(OpPassManager &pm, Stage last) {
  if (last >= Stage::Optimized) {
    pm.addPass(createCanonicalizerPass()); // our folds and patterns run here
    pm.addPass(createCSEPass());           // equal operations are computed once
  }
  if (last >= Stage::Linalg)
    pm.addPass(createLowerToLinalgPass());
  if (last >= Stage::Fused) {
    pm.addPass(createLinalgElementwiseOpFusionPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }
  if (last >= Stage::Buffers) {
    // Tensors become buffers. Arguments and results are plain row-major memrefs.
    bufferization::OneShotBufferizationOptions options;
    options.bufferizeFunctionBoundaries = true;
    options.setFunctionBoundaryTypeConversion(
        bufferization::LayoutMapOption::IdentityLayoutMap);
    pm.addPass(bufferization::createOneShotBufferizePass(options));
    // Insert the calls that free those buffers.
    bufferization::BufferDeallocationPipelineOptions dealloc;
    bufferization::buildBufferDeallocationPipeline(pm, dealloc);
    pm.addPass(createBufferizationToMemRefPass()); // clone -> alloc and copy
    pm.addPass(createCanonicalizerPass());
  }
  if (last >= Stage::Loops)
    pm.addPass(createConvertLinalgToLoopsPass());
  if (last >= Stage::LLVM) {
    pm.addPass(createConvertSCFToCFPass());
    pm.addPass(memref::createExpandStridedMetadataPass());
    pm.addPass(createLowerAffinePass());
    pm.addPass(createConvertToLLVMPass());
    pm.addPass(createReconcileUnrealizedCastsPass());
  }
}
