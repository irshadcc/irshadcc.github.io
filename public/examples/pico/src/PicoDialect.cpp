// What the Pico operations mean to the compiler: their shape rules, folds and rewrites.
#include "PicoDialect.h"

#include "mlir/Dialect/CommonFolders.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace pico;

#include "PicoDialect.cpp.inc"

#define GET_OP_CLASSES
#include "PicoOps.cpp.inc"

void PicoDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "PicoOps.cpp.inc"
      >();
}

// Folding produces attributes. This turns a folded attribute back into an operation.
Operation *PicoDialect::materializeConstant(OpBuilder &builder, Attribute value,
                                            Type type, Location loc) {
  return builder.create<ConstantOp>(loc, type, cast<ElementsAttr>(value));
}

//===----------------------------------------------------------------------===//
// Shape rules
//===----------------------------------------------------------------------===//

static RankedTensorType tensorOf(Value v) {
  return cast<RankedTensorType>(v.getType());
}

// NumPy's rule: line the shapes up from the right. Two sizes agree if they are equal or if
// one of them is 1 (or missing).
static LogicalResult inferBroadcast(std::optional<Location> loc, ValueRange operands,
                                    SmallVectorImpl<Type> &results) {
  RankedTensorType lhs = tensorOf(operands[0]), rhs = tensorOf(operands[1]);
  int64_t rank = std::max(lhs.getRank(), rhs.getRank());
  SmallVector<int64_t> shape(rank);
  for (int64_t i = 1; i <= rank; ++i) {
    int64_t a = i <= lhs.getRank() ? lhs.getDimSize(lhs.getRank() - i) : 1;
    int64_t b = i <= rhs.getRank() ? rhs.getDimSize(rhs.getRank() - i) : 1;
    if (a != b && a != 1 && b != 1)
      return emitOptionalError(loc, "cannot broadcast ", lhs, " with ", rhs);
    shape[rank - i] = a == 1 ? b : a;
  }
  results.push_back(RankedTensorType::get(shape, lhs.getElementType()));
  return success();
}

// The three elementwise operations share the rule above.
#define BROADCAST_SHAPE_RULE(OP)                                                         \
  LogicalResult OP::inferReturnTypes(MLIRContext *, std::optional<Location> loc,         \
                                     ValueRange operands, DictionaryAttr,                \
                                     OpaqueProperties, RegionRange,                      \
                                     SmallVectorImpl<Type> &results) {                   \
    return inferBroadcast(loc, operands, results);                                       \
  }
BROADCAST_SHAPE_RULE(AddOp)
BROADCAST_SHAPE_RULE(SubOp)
BROADCAST_SHAPE_RULE(MulOp)
#undef BROADCAST_SHAPE_RULE

LogicalResult MatMulOp::inferReturnTypes(MLIRContext *, std::optional<Location> loc,
                                         ValueRange operands, DictionaryAttr,
                                         OpaqueProperties, RegionRange,
                                         SmallVectorImpl<Type> &results) {
  RankedTensorType lhs = tensorOf(operands[0]), rhs = tensorOf(operands[1]);
  if (lhs.getRank() != 2 || rhs.getRank() != 2)
    return emitOptionalError(loc, "matmul needs two matrices, got ", lhs, " and ", rhs);
  if (lhs.getDimSize(1) != rhs.getDimSize(0))
    return emitOptionalError(loc, "matmul inner sizes differ: ", lhs, " and ", rhs);
  results.push_back(RankedTensorType::get({lhs.getDimSize(0), rhs.getDimSize(1)},
                                          lhs.getElementType()));
  return success();
}

LogicalResult TransposeOp::inferReturnTypes(MLIRContext *, std::optional<Location> loc,
                                            ValueRange operands, DictionaryAttr,
                                            OpaqueProperties, RegionRange,
                                            SmallVectorImpl<Type> &results) {
  RankedTensorType input = tensorOf(operands[0]);
  if (input.getRank() != 2)
    return emitOptionalError(loc, "transpose needs a matrix, got ", input);
  results.push_back(RankedTensorType::get({input.getDimSize(1), input.getDimSize(0)},
                                          input.getElementType()));
  return success();
}

//===----------------------------------------------------------------------===//
// Folds: simplifications that create no new operation
//===----------------------------------------------------------------------===//

OpFoldResult ConstantOp::fold(FoldAdaptor) { return getValue(); }

// Compute the result now if both operands are constants of the same shape.
template <typename Fn>
static OpFoldResult foldConstants(Attribute lhs, Attribute rhs, Fn fn) {
  auto a = dyn_cast_or_null<ElementsAttr>(lhs);
  auto b = dyn_cast_or_null<ElementsAttr>(rhs);
  if (!a || !b || a.getType() != b.getType())
    return {};
  return constFoldBinaryOp<FloatAttr, FloatAttr::ValueType, /*PoisonAttr=*/void>({a, b}, fn);
}

// Is this attribute a constant tensor with every element equal to `x`?
static bool isSplatOf(Attribute attr, float x) {
  auto elements = dyn_cast_or_null<SplatElementsAttr>(attr);
  return elements && elements.getSplatValue<APFloat>().isExactlyValue(x);
}

OpFoldResult AddOp::fold(FoldAdaptor adaptor) {
  return foldConstants(adaptor.getLhs(), adaptor.getRhs(),
                       [](APFloat a, const APFloat &b) { return a + b; });
}

OpFoldResult SubOp::fold(FoldAdaptor adaptor) {
  return foldConstants(adaptor.getLhs(), adaptor.getRhs(),
                       [](APFloat a, const APFloat &b) { return a - b; });
}

OpFoldResult MulOp::fold(FoldAdaptor adaptor) {
  // x * 1 is x, as long as broadcasting does not change the shape.
  if (isSplatOf(adaptor.getRhs(), 1.0f) && getLhs().getType() == getType())
    return getLhs();
  return foldConstants(adaptor.getLhs(), adaptor.getRhs(),
                       [](APFloat a, const APFloat &b) { return a * b; });
}

OpFoldResult TransposeOp::fold(FoldAdaptor) {
  // (x')' is x.
  if (auto inner = getInput().getDefiningOp<TransposeOp>())
    return inner.getInput();
  return {};
}

//===----------------------------------------------------------------------===//
// Rewrite patterns: simplifications that do create new operations
//===----------------------------------------------------------------------===//

// b' @ a'  ->  (a @ b)'      One transpose instead of two.
struct MatMulOfTransposes : OpRewritePattern<MatMulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(MatMulOp op, PatternRewriter &rewriter) const override {
    auto lhs = op.getLhs().getDefiningOp<TransposeOp>();
    auto rhs = op.getRhs().getDefiningOp<TransposeOp>();
    if (!lhs || !rhs)
      return failure();
    // If something else needs b' or a', they stay, and the rewrite would only add work.
    if (!lhs->hasOneUse() || !rhs->hasOneUse())
      return failure();
    Value product = rewriter.create<MatMulOp>(op.getLoc(), rhs.getInput(), lhs.getInput());
    rewriter.replaceOpWithNewOp<TransposeOp>(op, product);
    return success();
  }
};

void MatMulOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                           MLIRContext *context) {
  patterns.add<MatMulOfTransposes>(context);
}
