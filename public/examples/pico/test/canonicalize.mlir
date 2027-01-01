// RUN: pico-opt %s --canonicalize --split-input-file | FileCheck %s

// CHECK-LABEL: @double_transpose
// CHECK-SAME:    %[[X:.*]]: tensor<2x3xf32>
// CHECK-NEXT:    return %[[X]]
func.func @double_transpose(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
  %0 = pico.transpose %x : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %1 = pico.transpose %0 : (tensor<3x2xf32>) -> tensor<2x3xf32>
  return %1 : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: @matmul_of_transposes
// CHECK-SAME:    %[[A:.*]]: tensor<2x3xf32>, %[[B:.*]]: tensor<3x4xf32>
// CHECK-NEXT:    %[[P:.*]] = pico.matmul %[[A]], %[[B]]
// CHECK-NEXT:    %[[T:.*]] = pico.transpose %[[P]]
// CHECK-NEXT:    return %[[T]]
func.func @matmul_of_transposes(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>) -> tensor<4x2xf32> {
  %0 = pico.transpose %b : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %1 = pico.transpose %a : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %2 = pico.matmul %0, %1 : (tensor<4x3xf32>, tensor<3x2xf32>) -> tensor<4x2xf32>
  return %2 : tensor<4x2xf32>
}

// -----

// CHECK-LABEL: @constants
// CHECK-NEXT:    %[[C:.*]] = pico.constant dense<[4.000000e+00, 6.000000e+00]>
// CHECK-NEXT:    return %[[C]]
func.func @constants() -> tensor<2xf32> {
  %0 = pico.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %1 = pico.constant dense<[3.0, 4.0]> : tensor<2xf32>
  %2 = pico.add %0, %1 : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %2 : tensor<2xf32>
}

// -----

// Multiplying by 1 is the identity only if the shape stays the same.
// CHECK-LABEL: @times_one
// CHECK-SAME:    %[[X:.*]]: tensor<3xf32>
// CHECK:         %[[M:.*]] = pico.mul %[[X]], %{{.*}} -> tensor<2x3xf32>
// CHECK:         return %[[X]], %[[M]]
func.func @times_one(%x: tensor<3xf32>) -> (tensor<3xf32>, tensor<2x3xf32>) {
  %one = pico.constant dense<1.0> : tensor<f32>
  %ones = pico.constant dense<1.0> : tensor<2x3xf32>
  %0 = pico.mul %one, %x : (tensor<f32>, tensor<3xf32>) -> tensor<3xf32>
  %1 = pico.mul %x, %ones : (tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0, %1 : tensor<3xf32>, tensor<2x3xf32>
}
