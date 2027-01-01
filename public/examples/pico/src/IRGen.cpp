// Syntax tree -> the pico dialect, inside func.func operations.
#include "Ast.h"
#include "Passes.h"
#include "PicoDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringMap.h"

using namespace mlir;
using namespace pico;

namespace {

class IRGen {
public:
  explicit IRGen(MLIRContext *context)
      : builder(context), module(ModuleOp::create(builder.getUnknownLoc())) {}

  OwningOpRef<ModuleOp> run(const Program &program) {
    // Declare every function first, so that calls can refer to later ones.
    for (const Function &fn : program)
      if (failed(declare(fn)))
        return nullptr;
    for (const Function &fn : program)
      if (failed(emitBody(fn)))
        return nullptr;
    if (failed(verify(*module)))
      return nullptr;
    return std::move(module);
  }

private:
  RankedTensorType typeOf(const Shape &shape) {
    return RankedTensorType::get(shape, builder.getF32Type());
  }

  LogicalResult declare(const Function &fn) {
    bool isMain = fn.name == "main";
    if (isMain != !fn.result || (isMain && !fn.params.empty()))
      return emitError(fn.loc) << (isMain ? "main takes no parameters and returns nothing"
                                          : "this function needs a result shape");
    if (fn.name == "relu" || functions.count(fn.name))
      return emitError(fn.loc) << "'" << fn.name << "' is already defined";
    SmallVector<Type> inputs, results;
    for (const Param &param : fn.params)
      inputs.push_back(typeOf(param.shape));
    if (fn.result)
      results.push_back(typeOf(*fn.result));
    builder.setInsertionPointToEnd(module->getBody());
    auto op = builder.create<func::FuncOp>(fn.loc, fn.name,
                                           builder.getFunctionType(inputs, results));
    functions[fn.name] = op;
    return success();
  }

  LogicalResult emitBody(const Function &fn) {
    func::FuncOp func = functions[fn.name];
    Block *entry = func.addEntryBlock();
    builder.setInsertionPointToStart(entry);
    variables.clear();
    for (auto [param, value] : llvm::zip(fn.params, entry->getArguments()))
      if (!variables.try_emplace(param.name, value).second)
        return emitError(param.loc) << "'" << param.name << "' is already defined";

    bool returned = false;
    for (const Stmt &stmt : fn.body) {
      if (returned)
        return emitError(stmt.loc) << "this statement comes after a return";
      Value value = emit(*stmt.value);
      if (!value)
        return failure();
      switch (stmt.kind) {
      case Stmt::Let:
        if (!variables.try_emplace(stmt.name, value).second)
          return emitError(stmt.loc) << "'" << stmt.name << "' is already defined";
        break;
      case Stmt::Print:
        builder.create<PrintOp>(stmt.loc, value);
        break;
      case Stmt::Return:
        if (!fn.result)
          return emitError(stmt.loc) << "main returns nothing";
        if (value.getType() != typeOf(*fn.result))
          return emitError(stmt.loc) << "returning " << value.getType() << " from a function "
                                     << "declared to return " << typeOf(*fn.result);
        builder.create<func::ReturnOp>(stmt.loc, value);
        returned = true;
        break;
      }
    }
    if (fn.result && !returned)
      return emitError(fn.loc) << "'" << fn.name << "' does not return a value";
    if (!fn.result)
      builder.create<func::ReturnOp>(fn.loc);
    return success();
  }

  // Create an operation whose result type follows from its operands. The dialect's own shape
  // rule reports the error if there is one.
  template <typename OpTy> Value create(Location loc, ValueRange operands) {
    SmallVector<Type> types;
    if (failed(OpTy::inferReturnTypes(builder.getContext(), loc, operands, /*attributes=*/{},
                                      /*properties=*/nullptr, /*regions=*/{}, types)))
      return nullptr;
    return builder.create<OpTy>(loc, types, operands);
  }

  // Emit the operations that compute `expr`, and return the SSA value holding its result.
  Value emit(const Expr &expr) {
    if (expr.kind == Expr::Literal)
      return builder.create<ConstantOp>(
          expr.loc, DenseElementsAttr::get(typeOf(expr.shape), ArrayRef<float>(expr.values)));

    if (expr.kind == Expr::Variable) {
      if (Value value = variables.lookup(expr.name))
        return value;
      emitError(expr.loc) << "unknown variable '" << expr.name << "'";
      return nullptr;
    }

    SmallVector<Value> args;
    for (const ExprPtr &arg : expr.args) {
      args.push_back(emit(*arg));
      if (!args.back())
        return nullptr;
    }
    if (expr.kind == Expr::Transpose)
      return create<TransposeOp>(expr.loc, args);
    if (expr.kind == Expr::Call)
      return emitCall(expr, args);
    switch (expr.op) {
    case '+':
      return create<AddOp>(expr.loc, args);
    case '-':
      return create<SubOp>(expr.loc, args);
    case '*':
      return create<MulOp>(expr.loc, args);
    default:
      return create<MatMulOp>(expr.loc, args);
    }
  }

  Value emitCall(const Expr &expr, ArrayRef<Value> args) {
    if (expr.name == "relu" && args.size() == 1)
      return builder.create<ReluOp>(expr.loc, args[0]);
    func::FuncOp callee = functions.lookup(expr.name);
    if (!callee || expr.name == "main") {
      emitError(expr.loc) << "no function '" << expr.name << "' to call here";
      return nullptr;
    }
    if (TypeRange(ValueRange(args)) != TypeRange(callee.getArgumentTypes())) {
      InFlightDiagnostic diag = emitError(expr.loc) << "'" << expr.name << "' expects ("
                                                    << callee.getArgumentTypes() << ") but got ("
                                                    << TypeRange(ValueRange(args)) << ")";
      return nullptr;
    }
    return builder.create<func::CallOp>(expr.loc, callee, args).getResult(0);
  }

  OpBuilder builder;
  OwningOpRef<ModuleOp> module;
  llvm::StringMap<func::FuncOp> functions;
  llvm::StringMap<Value> variables;
};

} // namespace

OwningOpRef<ModuleOp> pico::generateIR(const Program &program, MLIRContext *context) {
  return IRGen(context).run(program);
}
