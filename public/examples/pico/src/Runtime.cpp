// The only function a compiled Pico program calls that the compiler did not generate.
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include <cstdio>

static void printNested(const DynamicMemRefType<float> &m, int64_t dim, int64_t offset) {
  if (dim == m.rank) {
    std::printf("%g", m.data[offset]);
    return;
  }
  std::printf("[");
  for (int64_t i = 0; i < m.sizes[dim]; ++i) {
    if (i > 0) // rows go on their own lines
      std::printf(dim + 1 < m.rank ? ",\n%*s" : ", ", int(dim + 1), "");
    printNested(m, dim + 1, offset + i * m.strides[dim]);
  }
  std::printf("]");
}

// The name MLIR gives the C interface of @pico_print.
extern "C" void _mlir_ciface_pico_print(UnrankedMemRefType<float> *tensor) {
  DynamicMemRefType<float> m(*tensor);
  printNested(m, 0, m.offset);
  std::printf("\n");
}
