// The Pico compiler: reads a .pico file, and runs it or prints one of its intermediate forms.
#include "Passes.h"

#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"

using namespace mlir;
namespace cl = llvm::cl;

enum class Emit { Pico, Optimized, Linalg, Fused, Buffers, Loops, LLVM, LLVMIR, Run };

static cl::opt<std::string> input(cl::Positional, cl::desc("<file.pico>"), cl::Required);
static cl::opt<Emit> emit(
    "emit", cl::desc("Print this form of the program instead of running it"),
    cl::init(Emit::Run),
    cl::values(clEnumValN(Emit::Pico, "pico", "the pico dialect, as generated"),
               clEnumValN(Emit::Optimized, "opt", "after canonicalization and CSE"),
               clEnumValN(Emit::Linalg, "linalg", "linalg on tensors"),
               clEnumValN(Emit::Fused, "fused", "after fusing elementwise operations"),
               clEnumValN(Emit::Buffers, "buffers", "linalg on memrefs"),
               clEnumValN(Emit::Loops, "loops", "scf loops"),
               clEnumValN(Emit::LLVM, "llvm", "the LLVM dialect"),
               clEnumValN(Emit::LLVMIR, "llvm-ir", "LLVM IR, for clang")));

extern "C" void _mlir_ciface_pico_print(void *); // in Runtime.cpp

static int printLLVMIR(ModuleOp module) {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> llvmModule = translateModuleToLLVMIR(module, context);
  if (!llvmModule)
    return 1;
  llvmModule->print(llvm::outs(), nullptr);
  return 0;
}

static int run(ModuleOp module) {
  if (!module.lookupSymbol("main")) {
    llvm::errs() << input << ": error: there is no main function to run\n";
    return 1;
  }
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  ExecutionEngineOptions options;
  options.transformer = makeOptimizingTransformer(/*optLevel=*/3, /*sizeLevel=*/0, nullptr);
  auto engine = ExecutionEngine::create(module, options);
  if (!engine) {
    llvm::errs() << "JIT error: " << llvm::toString(engine.takeError()) << "\n";
    return 1;
  }
  // Tell the JIT where the runtime function lives in this process.
  (*engine)->registerSymbols([](llvm::orc::MangleAndInterner mangle) {
    llvm::orc::SymbolMap symbols;
    symbols[mangle("_mlir_ciface_pico_print")] = {
        llvm::orc::ExecutorAddr::fromPtr(&_mlir_ciface_pico_print),
        llvm::JITSymbolFlags::Exported};
    return symbols;
  });
  if (llvm::Error error = (*engine)->invokePacked("main")) {
    llvm::errs() << "JIT error: " << llvm::toString(std::move(error)) << "\n";
    return 1;
  }
  return 0;
}

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  registerPassManagerCLOptions(); // --mlir-print-ir-after-all and friends
  cl::ParseCommandLineOptions(argc, argv, "Pico compiler\n");

  auto file = llvm::MemoryBuffer::getFile(input);
  if (!file) {
    llvm::errs() << input << ": error: " << file.getError().message() << "\n";
    return 1;
  }
  StringRef source = (*file)->getBuffer();

  DialectRegistry registry;
  pico::registerDialects(registry);
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  // Print errors with the source line and a caret under the column.
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(*file), llvm::SMLoc());
  SourceMgrDiagnosticHandler diagnostics(sourceMgr, &context);

  std::optional<pico::Program> program = pico::parse(source, input, &context);
  if (!program)
    return 1;
  OwningOpRef<ModuleOp> module = pico::generateIR(*program, &context);
  if (!module)
    return 1;

  // Emit's first values are the pipeline's stages; the last two need all of them.
  PassManager pm(&context);
  if (failed(applyPassManagerCLOptions(pm)))
    return 1;
  pico::buildPipeline(pm, emit <= Emit::LLVM ? pico::Stage(emit.getValue()) : pico::Stage::LLVM);
  if (failed(pm.run(*module)))
    return 1;

  if (emit == Emit::Run)
    return run(*module);
  if (emit == Emit::LLVMIR)
    return printLLVMIR(*module);
  module->print(llvm::outs());
  return 0;
}
