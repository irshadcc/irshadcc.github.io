// The pico dialect -> linalg on tensors. One conversion pattern per operation.
#include "Passes.h"
#include "PicoDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace pico;

namespace {

Value emptyLike(OpBuilder &b, Location loc, Value result) {
  auto type = cast<RankedTensorType>(result.getType());
  return b.create<tensor::EmptyOp>(loc, type.getShape(), type.getElementType());
}

// How an operand is read inside a loop nest over the result's dimensions. A size-1 dimension
// that is being stretched is always read at index 0; missing leading dimensions are left out.
//   tensor<2xf32> in a 3 x 2 result:    (d0, d1) -> (d1)
//   tensor<3x1xf32> in a 3 x 2 result:  (d0, d1) -> (d0, 0)
AffineMap broadcastMap(Value operand, RankedTensorType result) {
  auto type = cast<RankedTensorType>(operand.getType());
  MLIRContext *context = result.getContext();
  int64_t missing = result.getRank() - type.getRank();
  SmallVector<AffineExpr> exprs;
  for (int64_t i = 0; i < type.getRank(); ++i) {
    bool stretched = type.getDimSize(i) == 1 && result.getDimSize(missing + i) != 1;
    exprs.push_back(stretched ? getAffineConstantExpr(0, context)
                              : getAffineDimExpr(missing + i, context));
  }
  return AffineMap::get(result.getRank(), 0, exprs, context);
}

// Build a linalg.generic that computes every element of `op`'s result from the elements of its
// operands. `body` emits the arithmetic for one element.
void replaceWithElementwise(Operation *op, ValueRange operands, PatternRewriter &rewriter,
                            function_ref<Value(Location, ValueRange)> body) {
  Location loc = op->getLoc();
  auto type = cast<RankedTensorType>(op->getResult(0).getType());
  SmallVector<AffineMap> maps;
  for (Value operand : operands)
    maps.push_back(broadcastMap(operand, type));
  maps.push_back(rewriter.getMultiDimIdentityMap(type.getRank())); // the output
  SmallVector<utils::IteratorType> loops(type.getRank(), utils::IteratorType::parallel);
  Value init = emptyLike(rewriter, loc, op->getResult(0));
  rewriter.replaceOpWithNewOp<linalg::GenericOp>(
      op, type, operands, init, maps, loops,
      [&](OpBuilder &b, Location loc, ValueRange elements) {
        b.create<linalg::YieldOp>(loc, body(loc, elements));
      });
}

struct ConstantLowering : OpConversionPattern<ConstantOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ConstantOp op, OpAdaptor,
                                ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, cast<TypedAttr>(op.getValue()));
    return success();
  }
};

// pico.add -> arith.addf on each element, and the same for sub and mul.
template <typename PicoOp, typename ArithOp>
struct BinaryLowering : OpConversionPattern<PicoOp> {
  using OpConversionPattern<PicoOp>::OpConversionPattern;
  LogicalResult matchAndRewrite(PicoOp op, typename PicoOp::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    replaceWithElementwise(op, adaptor.getOperands(), rewriter,
                           [&](Location loc, ValueRange e) -> Value {
                             return rewriter.create<ArithOp>(loc, e[0], e[1]);
                           });
    return success();
  }
};

struct ReluLowering : OpConversionPattern<ReluOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(ReluOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value zero = rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getF32FloatAttr(0));
    replaceWithElementwise(op, adaptor.getOperands(), rewriter,
                           [&](Location loc, ValueRange e) -> Value {
                             return rewriter.create<arith::MaximumFOp>(loc, e[0], zero);
                           });
    return success();
  }
};

struct MatMulLowering : OpConversionPattern<MatMulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(MatMulOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value empty = emptyLike(rewriter, loc, op.getResult());
    // linalg.matmul adds to its output, so the output has to start at zero.
    Value zero = rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0));
    Value zeros = rewriter.create<linalg::FillOp>(loc, zero, empty).getResult(0);
    rewriter.replaceOpWithNewOp<linalg::MatmulOp>(op, adaptor.getOperands(), zeros);
    return success();
  }
};

struct TransposeLowering : OpConversionPattern<TransposeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(TransposeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Value init = emptyLike(rewriter, op.getLoc(), op.getResult());
    rewriter.replaceOpWithNewOp<linalg::TransposeOp>(op, adaptor.getInput(), init,
                                                     ArrayRef<int64_t>{1, 0});
    return success();
  }
};

// pico.print -> a call to pico_print in Runtime.cpp. The runtime function takes a buffer of any
// rank, so the tensor is viewed as a memref and its shape is erased from the type.
struct PrintLowering : OpConversionPattern<PrintOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(PrintOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto tensor = cast<RankedTensorType>(op.getInput().getType());
    auto buffer = MemRefType::get(tensor.getShape(), tensor.getElementType());
    auto anyRank = UnrankedMemRefType::get(tensor.getElementType(), /*memorySpace=*/0);
    Value view = rewriter.create<bufferization::ToMemrefOp>(loc, buffer, adaptor.getInput(),
                                                            /*read_only=*/true);
    Value erased = rewriter.create<memref::CastOp>(loc, anyRank, view);
    rewriter.replaceOpWithNewOp<func::CallOp>(op, "pico_print", TypeRange(), erased);
    return success();
  }
};

struct LowerToLinalgPass : PassWrapper<LowerToLinalgPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerToLinalgPass)

  StringRef getArgument() const override { return "pico-to-linalg"; }
  StringRef getDescription() const override { return "Lower pico to linalg on tensors"; }

  // Dialects whose operations this pass creates.
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, bufferization::BufferizationDialect,
                    func::FuncDialect, linalg::LinalgDialect, memref::MemRefDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    declarePrint(module);

    // Success means that no pico operation is left.
    ConversionTarget target(getContext());
    target.addIllegalDialect<PicoDialect>();
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

    RewritePatternSet patterns(&getContext());
    patterns.add<ConstantLowering, BinaryLowering<AddOp, arith::AddFOp>,
                 BinaryLowering<SubOp, arith::SubFOp>, BinaryLowering<MulOp, arith::MulFOp>,
                 ReluLowering, MatMulLowering, TransposeLowering, PrintLowering>(&getContext());
    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }

  // func.func private @pico_print(memref<*xf32>) attributes {llvm.emit_c_interface}
  void declarePrint(ModuleOp module) {
    if (module.lookupSymbol("pico_print"))
      return;
    auto b = OpBuilder::atBlockBegin(module.getBody());
    auto type = b.getFunctionType(UnrankedMemRefType::get(b.getF32Type(), 0), {});
    auto print = b.create<func::FuncOp>(module.getLoc(), "pico_print", type);
    print.setPrivate();
    print->setAttr("llvm.emit_c_interface", b.getUnitAttr());
  }
};

} // namespace

std::unique_ptr<Pass> pico::createLowerToLinalgPass() {
  return std::make_unique<LowerToLinalgPass>();
}
