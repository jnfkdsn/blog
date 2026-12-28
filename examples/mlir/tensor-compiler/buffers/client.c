// Native x86-64 C client of @both. Directly linked against the AOT object.
#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  int32_t *allocated, *aligned;
  int64_t offset, sizes[2], strides[2];
} Matrix;
typedef struct {
  int32_t *allocated, *aligned;
  int64_t offset, sizes[1], strides[1];
} Vector;
typedef struct { Matrix c, z; } Pair;

extern void _mlir_ciface_both(Pair *, Matrix *, Matrix *, Matrix *, Vector *);
extern int32_t probe(void);

static int32_t *at(Matrix *x, int i, int j) {
  assert(0 <= i && i < x->sizes[0] && 0 <= j && j < x->sizes[1]);
  return x->aligned + x->offset + i*x->strides[0] + j*x->strides[1];
}

int main(void) {
  int32_t a[] = {1,2,3,4}, b[] = {2,0,-1,1,3,2}, v[] = {10,-2,4};
  int32_t d[] = {-77,-77,5,-77,6,-77,7,-77,-77,-77,8,-77,9,-77,10,-77};
  Matrix A = {a,a,0,{2,2},{2,1}}, B = {b,b,0,{2,3},{3,1}};
  Matrix D = {d,d,2,{2,3},{8,2}};
  Vector bias = {v,v,0,{3},{1}};
  Pair out;
  _mlir_ciface_both(&out, &A, &B, &D, &bias);
  assert(out.c.allocated != out.z.allocated);
  assert(*at(&out.c,1,0) == 18 && *at(&out.z,1,0) == 28);
  assert(*at(&out.c,1,2) == 15 && *at(&out.z,1,2) == 19);
  printf("C[1,2]=%d Z[1,2]=%d probe=%d\n", *at(&out.c,1,2), *at(&out.z,1,2), probe());
  *at(&out.z,1,2) = 0;
  assert(*at(&out.c,1,2) == 15 && d[14] == 10);
  free(out.z.allocated);
  free(out.c.allocated);
}
