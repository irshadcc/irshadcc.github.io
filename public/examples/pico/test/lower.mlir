// RUN: pico-opt %s --pico-to-linalg | FileCheck %s

// The size-2 operand is read with the column index alone: that is broadcasting.
// CHECK-DAG: #[[ALL:.*]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[COL:.*]] = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: @broadcast
// CHECK-NOT:     pico.
// CHECK:         linalg.generic {indexing_maps = [#[[ALL]], #[[COL]], #[[ALL]]], iterator_types = ["parallel", "parallel"]}
// CHECK:           arith.addf
func.func @broadcast(%x: tensor<3x2xf32>, %b: tensor<2xf32>) -> tensor<3x2xf32> {
  %0 = pico.add %x, %b : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3x2xf32>
  return %0 : tensor<3x2xf32>
}
