#pragma once
#include <stddef.h>
#include <stdint.h>

// Linux x86-64. Dense, native float32, in order A[2,3], W[3,2], b[2], C[2,2],
// Y[2,2]. Inputs borrowed, outputs separately writable. All descriptors,
// report and observer state are outside the tensor regions and stable.
typedef struct { float *p; size_t count; } Span;
typedef void (*Observer)(float first);
typedef struct { int pc, dispatches, dots, posts, commits; } Report;
enum { DIRECT, PLAN, MIXED };
enum { OK, INVALID, OVERLAP, INTERRUPTED };
// stop=1 interrupts post after element zero; a non-null observer publishes
// that first element, including on failure. The callback cannot reenter.
typedef int (*Entry)(const Span *, size_t, int mode, int stage, int stop, Observer, Report *);
int pair_v1(const Span *, size_t, int, int, int, Observer, Report *);
