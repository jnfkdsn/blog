// A native caller for inputs/pair.mlir. Only the public API is visible here.
#include "mt.h"
#include <stdio.h>
#include <string.h>

int main(void) {
  float x[] = {1, -2, 3, 4, 0, -1}, w[] = {2, 0, 1, 5, 1, -2}, b[] = {1, 2};
  MtTensor in[] = {
    {x, sizeof x, MT_CPU, MT_F32, 2, {2, 3}, {3, 1}},
    {w, sizeof w, MT_CPU, MT_F32, 2, {3, 2}, {2, 1}},
    {b, sizeof b, MT_CPU, MT_F32, 1, {2}, {1}},
  };
  float c[4], y[4], next_c[4], next_y[4];
  MtTensor out[] = {
    {c, sizeof c, MT_CPU, MT_F32, 2, {2, 2}, {2, 1}},
    {y, sizeof y, MT_CPU, MT_F32, 2, {2, 2}, {2, 1}},
  };
  if (mt_run_v1(in, 3, out, 2) != MT_OK) return 1;

  b[0] = -9;
  b[1] = 19;
  out[0].data = next_c;
  out[1].data = next_y;
  if (mt_run_v1(in, 3, out, 2) != MT_OK) return 2;
  const float product[] = {3, -16, 7, 2};
  const float first[] = {4, 0, 8, 4}, second[] = {0, 3, 0, 21};
  if (memcmp(c, product, sizeof c) || memcmp(next_c, product, sizeof next_c) ||
      memcmp(y, first, sizeof y) || memcmp(next_y, second, sizeof next_y)) return 3;

  // Reject aliasing before the first write, including partial overlap.
  float shared[] = {11, 12, 13, 14, 15}, old[5];
  memcpy(old, shared, sizeof shared);
  out[0].data = shared;
  out[1].data = shared + 1;
  if (mt_run_v1(in, 3, out, 2) != MT_OVERLAP ||
      memcmp(shared, old, sizeof old)) return 4;
  printf("C[0,1]=%g  Y[0,1]=%g then %g  overlap rejected\n", c[1], y[1], next_y[1]);
  return 0;
}
