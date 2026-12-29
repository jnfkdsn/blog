#include "mt/Lower.h"

// In the baseline, every expression always writes its own scratch tensor.
// A replacement may bind a value to an output of the same type.
void mlir::mt::place(func::FuncOp, Buffers &) {}
