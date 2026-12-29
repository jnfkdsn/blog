#include "pair.h"
#include <string.h>

typedef struct {
    const Span *s;
    float *c, *y;
    float private_c[4], private_y[4];
    int stage, stop;
    Observer observe;
    Report *r;
} Frame;
typedef struct { int pc; int (*call)(Frame *); } Step;

static int bind_c(Frame *f) {
    f->c = f->stage ? f->private_c : f->s[3].p;
    return OK;
}
static int bind_y(Frame *f) {
    f->y = f->stage ? f->private_y : f->s[4].p;
    return OK;
}
// Force a single out-of-line implementation of each computational kernel.
static __attribute__((noinline)) int dot(Frame *f) {
    ++f->r->dots;
    const float *a = f->s[0].p, *w = f->s[1].p;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            float sum = 0;
            for (int k = 0; k < 3; ++k) sum = sum + a[3*i+k] * w[2*k+j];
            f->c[2*i+j] = sum;
        }
    return OK;
}
static __attribute__((noinline)) int post(Frame *f) {
    ++f->r->posts;
    for (int i = 0; i < 4; ++i) {
        float z = f->c[i] + f->s[2].p[i%2];
        f->y[i] = z < 0 ? 0 : z;
        if (!i && f->observe) f->observe(f->y[0]);
        if (!i && f->stop) return INTERRUPTED;
    }
    return OK;
}
static int deliver(Frame *f) {
    if (f->stage) {
        memcpy(f->s[3].p, f->c, sizeof f->private_c);
        memcpy(f->s[4].p, f->y, sizeof f->private_y);
    }
    ++f->r->commits;
    return OK;
}
#include "calls.inc"

static int interpret(Frame *f, const Step *code, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        ++f->r->dispatches;
        f->r->pc = code[i].pc;
        int rc = code[i].call(f);
        if (rc) return rc;
    }
    return OK;
}

// Trusted caller promises the capacities and lifetimes. A range check cannot
// recover allocation boundaries from an arbitrary pointer.
static int check(const Span *s) {
    const size_t sizes[] = {6, 6, 2, 4, 4};
    uintptr_t start[5], end[5];
    for (int i = 0; i < 5; ++i) {
        start[i] = (uintptr_t)s[i].p;
        size_t bytes = sizes[i] * sizeof(float);
        if (!start[i] || start[i] % _Alignof(float) || s[i].count != sizes[i] ||
            start[i] > UINTPTR_MAX - bytes) return INVALID;
        end[i] = start[i] + bytes;
        if (i >= 3)
            for (int j = 0; j < i; ++j)
                if (start[i] < end[j] && start[j] < end[i]) return OVERLAP;
    }
    return OK;
}

int pair_v1(const Span *s, size_t n, int mode, int stage, int stop,
            Observer observe, Report *r) {
    if (!r) return INVALID;
    *r = (Report){.pc = -1};
    if (!s || n != 5 || mode < DIRECT || mode > MIXED ||
        (stage != 0 && stage != 1) || (stop != 0 && stop != 1)) return INVALID;
    int rc = check(s);
    if (rc) return rc;
    Frame frame = {.s=s, .stage=stage, .stop=stop, .observe=observe, .r=r};
    if (mode == DIRECT) return direct(&frame);
    if (mode == PLAN) return interpret(&frame, plan, sizeof plan / sizeof *plan);
    return interpret(&frame, mixed, sizeof mixed / sizeof *mixed);
}
