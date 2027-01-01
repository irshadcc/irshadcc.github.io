// mlir-opt with the pico dialect and pass added: reads .mlir files and runs passes on them.
#include "Passes.h"

#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  pico::registerDialects(registry);
  mlir::registerAllPasses();
  mlir::registerPass(pico::createLowerToLinalgPass);
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Pico optimizer\n", registry));
}
