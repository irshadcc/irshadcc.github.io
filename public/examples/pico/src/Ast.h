// The abstract syntax tree the parser builds.
#pragma once

#include "mlir/IR/Location.h"
#include "llvm/ADT/StringRef.h"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace pico {

using Shape = std::vector<int64_t>; // [2, 3] is a matrix, [] is a scalar

struct Expr {
  enum Kind { Literal, Variable, Call, Binary, Transpose };
  Kind kind;
  mlir::Location loc;

  std::string name;                        // Variable, Call
  char op = 0;                             // Binary: '+', '-', '*' or '@'
  Shape shape;                             // Literal
  std::vector<float> values;               // Literal, in row-major order
  std::vector<std::unique_ptr<Expr>> args; // the children
};
using ExprPtr = std::unique_ptr<Expr>;

struct Stmt {
  enum Kind { Let, Return, Print };
  Kind kind;
  mlir::Location loc;
  std::string name; // Let
  ExprPtr value;
};

struct Param {
  std::string name;
  Shape shape;
  mlir::Location loc;
};

struct Function {
  std::string name;
  mlir::Location loc;
  std::vector<Param> params;
  std::optional<Shape> result; // main has none
  std::vector<Stmt> body;
};

using Program = std::vector<Function>;

// Returns nothing after reporting an error if the source is not a valid program.
std::optional<Program> parse(llvm::StringRef source, llvm::StringRef filename,
                             mlir::MLIRContext *context);

} // namespace pico
