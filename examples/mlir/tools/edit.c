// For the exact one-function input results/expanded.mlir.
#include "mlir-c/IR.h"
#include "mlir-c/BuiltinAttributes.h"
#include "mlir-c/BuiltinTypes.h"
#include "mlir-c/Dialect/Arith.h"
#include "mlir-c/Dialect/Func.h"
#include "mlir-c/Pass.h"
#include "mlir-c/Transforms.h"
#include <stdio.h>
#include <string.h>
#define S(s) mlirStringRefCreateFromCString(s)

static void chunk(MlirStringRef text, void *stream) {
  fwrite(text.data, 1, text.length, (FILE *)stream);
}

static MlirOperation findAdd(MlirModule m) {
  MlirOperation f = mlirBlockGetFirstOperation(mlirModuleGetBody(m));
  if (!mlirOperationIsNull(f) && mlirOperationGetNumRegions(f) == 1) {
    MlirBlock block = mlirRegionGetFirstBlock(mlirOperationGetRegion(f, 0));
    if (!mlirBlockIsNull(block))
      for (MlirOperation op = mlirBlockGetFirstOperation(block);
           !mlirOperationIsNull(op); op = mlirOperationGetNextInBlock(op))
        if (mlirStringRefEqual(mlirIdentifierStr(mlirOperationGetName(op)),
                               S("arith.addi")))
          return op;
  }
  return (MlirOperation){NULL};
}

int main(int argc, char **argv) {
  int trace = argc == 2 && !strcmp(argv[1], "--trace-edit");
  if (!trace && argc != 1) return 1;
  char text[4096];
  size_t n = fread(text, 1, sizeof(text) - 1, stdin);
  if (ferror(stdin) || !feof(stdin)) return 1;
  text[n] = 0;
  int status = 1;
  MlirContext ctx = mlirContextCreate();
  mlirDialectHandleRegisterDialect(mlirGetDialectHandle__arith__(), ctx);
  mlirDialectHandleRegisterDialect(mlirGetDialectHandle__func__(), ctx);
  mlirRegisterTransformsPasses();
  MlirModule m = mlirModuleCreateParse(ctx, mlirStringRefCreate(text, n));
  if (mlirModuleIsNull(m)) goto done;
  MlirOperation top = mlirModuleGetOperation(m);
  MlirOperation add = findAdd(m);
  MlirType i32 = mlirIntegerTypeGet(ctx, 32);
  if (mlirOperationIsNull(add) ||
      !mlirTypeEqual(mlirValueGetType(mlirOperationGetOperand(add, 1)), i32))
    goto release;
  MlirNamedAttribute value = mlirNamedAttributeGet(
      mlirIdentifierGet(ctx, S("value")), mlirIntegerAttrGet(i32, 8));
  MlirOperationState s = mlirOperationStateGet(
      S("arith.constant"), mlirOperationGetLocation(add));
  mlirOperationStateAddResults(&s, 1, &i32);
  mlirOperationStateAddAttributes(&s, 1, &value);
  MlirOperation c = mlirOperationCreate(&s);
  if (mlirOperationIsNull(c)) goto release;
  mlirBlockInsertOwnedOperationBefore(mlirOperationGetBlock(add), add, c);
  mlirOperationSetOperand(add, 1, mlirOperationGetResult(c, 0));
  if (!mlirOperationVerify(top)) goto release;
  if (trace) mlirOperationPrint(top, chunk, stderr);

  MlirPassManager pm = mlirPassManagerCreate(ctx);
  if (mlirLogicalResultIsSuccess(mlirParsePassPipeline(
          mlirPassManagerGetAsOpPassManager(pm),
          S("builtin.module(canonicalize)"), chunk, stderr)) &&
      mlirLogicalResultIsSuccess(mlirPassManagerRunOnOp(pm, top))) {
    mlirOperationPrint(top, chunk, stdout);
    status = 0;
  }
  mlirPassManagerDestroy(pm);
release:
  mlirModuleDestroy(m);
done:
  mlirContextDestroy(ctx);
  return status;
}
