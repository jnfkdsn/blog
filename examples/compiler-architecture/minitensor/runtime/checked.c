#include "mt.h"
#include <fenv.h>
#include <stdlib.h>
#include <xmmintrin.h>

typedef struct { int64_t rank, size[2]; } Spec;
typedef struct { uintptr_t begin, end; } Span;
typedef struct {
  float *base, *aligned;
  int64_t offset;
} Scalar;
typedef struct {
  float *base, *aligned;
  int64_t offset, size[1], stride[1];
} Vec;
typedef struct {
  float *base, *aligned;
  int64_t offset, size[2], stride[2];
} Mat;

// Spec is trusted, static and checked for overflow by mt-opt.
static uint64_t capacity(Spec s) {
  return sizeof(float) * s.size[0] * s.size[1];
}

static int check(const MtTensor *x, Spec s, Span *span) {
  if (x->device != MT_CPU || x->dtype != MT_F32)
    return MT_TYPE;
  if (x->rank != s.rank)
    return MT_SHAPE;
  int64_t step = 1;
  for (int i = s.rank - 1; i >= 0; --i) {
    if (x->size[i] != s.size[i])
      return MT_SHAPE;
    if (x->stride[i] != step)
      return MT_LAYOUT;
    step *= s.size[i];
  }
  uintptr_t p = (uintptr_t)x->data;
  uint64_t bytes = capacity(s);
  if (!p || p % _Alignof(float) || x->bytes < bytes || p > UINTPTR_MAX - bytes)
    return MT_RANGE;
  *span = (Span){p, p + bytes};
  return MT_OK;
}

// The generated file supplies a typed call and the signature of this graph.
#include "binding.inc"

int mt_run_v1(const MtTensor *in, size_t nin, const MtTensor *out, size_t nout) {
  if (nin != INPUTS || nout != OUTPUTS || (nin && !in) || !out)
    return MT_COUNT;
  // MXCSR bits: round to nearest, no DAZ or FTZ, all six exceptions masked.
  if (fegetround() != FE_TONEAREST || (_mm_getcsr() & 0xffc0u) != 0x1f80u)
    return MT_FP;
  Span spans[INPUTS + OUTPUTS];
  float *slots[SLOTS];
  for (size_t i = 0; i < nin + nout; ++i) {
    const MtTensor *x = i < nin ? in + i : out + (i - nin);
    size_t slot = i < nin ? i : i + STEPS;
    int rc = check(x, specs[slot], &spans[i]);
    if (rc != MT_OK)
      return rc;
    slots[slot] = x->data;
    if (i >= nin)
      for (size_t j = 0; j < i; ++j)
        if (spans[j].begin < spans[i].end && spans[i].begin < spans[j].end)
          return MT_OVERLAP;
  }

  size_t end = INPUTS;
  int status = MT_OK;
  while (end < INPUTS + STEPS) {
    slots[end] = malloc(capacity(specs[end]));
    if (!slots[end]) {
      status = MT_MEMORY;
      break;
    }
    ++end;
  }
  if (status == MT_OK)
    call_kernel(slots);
  while (end > INPUTS)
    free(slots[--end]);
  return status;
}
