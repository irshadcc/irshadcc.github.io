// The Pico dialect: one record per operation. mlir-tblgen turns this file into C++ classes.
#ifndef PICO_OPS
#define PICO_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Pico_Dialect : Dialect {
  let name = "pico";
  let cppNamespace = "::pico";
  let summary = "Tensor operations of the Pico language";
  let hasConstantMaterializer = 1;
}

// Every value in Pico is a tensor of f32 whose shape is known at compile time.
// A scalar is a tensor of rank 0.
def Pico_Tensor : StaticShapeTensorOf<[F32]>;

class Pico_Op<string mnemonic, list<Trait> traits = []>
    : Op<Pico_Dialect, mnemonic, traits>;

def ConstantOp : Pico_Op<"constant",
    [Pure, ConstantLike, AllTypesMatch<["value", "result"]>]> {
  let summary = "A tensor whose elements are known at compile time";
  let arguments = (ins ElementsAttr:$value);
  let results = (outs Pico_Tensor:$result);
  let assemblyFormat = "$value attr-dict";
  let hasFolder = 1;
}

// Shared by the three elementwise operations with two operands.
class Pico_BinaryOp<string mnemonic, list<Trait> traits = []>
    : Pico_Op<mnemonic, !listconcat(traits,
        [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>])> {
  let arguments = (ins Pico_Tensor:$lhs, Pico_Tensor:$rhs);
  let results = (outs Pico_Tensor:$result);
  let assemblyFormat =
      "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasFolder = 1;
}

def AddOp : Pico_BinaryOp<"add", [Commutative]> {
  let summary = "Elementwise a + b, with broadcasting";
}
def SubOp : Pico_BinaryOp<"sub"> {
  let summary = "Elementwise a - b, with broadcasting";
}
def MulOp : Pico_BinaryOp<"mul", [Commutative]> {
  let summary = "Elementwise a * b, with broadcasting";
}

def MatMulOp : Pico_Op<"matmul",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Matrix product of an m x k and a k x n tensor";
  let arguments = (ins Pico_Tensor:$lhs, Pico_Tensor:$rhs);
  let results = (outs Pico_Tensor:$result);
  let assemblyFormat =
      "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasCanonicalizer = 1;
}

def TransposeOp : Pico_Op<"transpose",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Swap the rows and columns of a matrix";
  let arguments = (ins Pico_Tensor:$input);
  let results = (outs Pico_Tensor:$result);
  let assemblyFormat =
      "$input attr-dict `:` functional-type(operands, results)";
  let hasFolder = 1;
}

def ReluOp : Pico_Op<"relu", [Pure, SameOperandsAndResultType]> {
  let summary = "Elementwise max(x, 0)";
  let arguments = (ins Pico_Tensor:$input);
  let results = (outs Pico_Tensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

// Not Pure: printing is a side effect, so the compiler must never delete it.
def PrintOp : Pico_Op<"print"> {
  let summary = "Print a tensor to standard output";
  let arguments = (ins Pico_Tensor:$input);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

#endif // PICO_OPS
