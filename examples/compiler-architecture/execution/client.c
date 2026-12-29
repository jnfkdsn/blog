// POSIX deployment probe. No calls to a compiler, Python or a graph runtime.
#include "pair.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

static int seen;
static void publish(float first) {
    assert(first == 4);
    ++seen;
}

static void show(const char *label, Report r, float *c, float *y) {
    printf("%-13s pc=%d dispatch=%d dot=%d post=%d commit=%d "
           "C=%.0f,%.0f,%.0f,%.0f Y=%.0f,%.0f,%.0f,%.0f events=%d\n",
           label, r.pc, r.dispatches, r.dots, r.posts, r.commits,
           c[0], c[1], c[2], c[3], y[0], y[1], y[2], y[3], seen);
}

static void exercise(Entry entry, int mode) {
    const char *names[] = {"direct", "plan", "mixed"};
    const int steps[] = {0,5,3}, interrupted[] = {0,4,2};
    float a[] = {1,-2,3,4,0,-1}, w[] = {2,0,1,5,1,-2}, b[] = {1,2};
    float storage[8], *c = storage, *y = storage+4, c2[4], y2[4];
    Span s[] = {{a,6},{w,6},{b,2},{c,4},{y,4}};
    const float expected[] = {3,-16,7,2,4,0,8,4}, second[] = {0,3,0,21};
    Report r;
    seen = 0;
    printf("[%s]\n", names[mode]);
    s[2].count = 1;
    assert(entry(s,5,mode,0,0,NULL,&r) == INVALID && r.pc == -1 && r.dots == 0);
    s[2].count = 2;
    s[4].p = c+3;
    assert(entry(s,5,mode,0,0,NULL,&r) == OVERLAP && r.pc == -1 && r.dots == 0);
    s[4].p = y;
    puts("guard: short b / partial overlap rejected before dot");
    for (int stage = 0; stage <= 1; ++stage) {
        for (int i = 0; i < 8; ++i) storage[i] = -99;
        assert(entry(s,5,mode,stage,1,NULL,&r) == INTERRUPTED);
        assert(r.pc == 3 && r.dispatches == interrupted[mode] && r.dots == 1 &&
               r.posts == 1 && !r.commits);
        for (int i = 0; i < 8; ++i)
            assert(storage[i] == (!stage && i < 5 ? expected[i] : -99));
        show(stage ? "staged stop" : "exposed stop", r, c, y);
    }
    assert(entry(s,5,mode,1,1,publish,&r) == INTERRUPTED && seen == 1);
    show("observed stop", r, c, y);
    // Deliberate counterexample: a second execution with the same effect.
    assert(entry(s,5,mode,1,0,publish,&r) == OK && seen == 2);
    assert(r.pc == 4 && r.dispatches == steps[mode] && r.dots == 1 && r.posts == 1 &&
           r.commits == 1 && !memcmp(storage, expected, sizeof storage));
    show("unsafe retry", r, c, y);

    s[3].p = c2;
    s[4].p = y2;
    b[0] = -9;
    b[1] = 19;
    assert(entry(s,5,mode,0,0,NULL,&r) == OK && !memcmp(c2,expected,sizeof c2) &&
           !memcmp(y2,second,sizeof y2));
    show("new request", r, c2, y2);
    y2[0] = -1;
    assert(!memcmp(storage,expected,sizeof storage) && c2[0] == 3);

    // Six valid floats in the order of W-transpose. The ABI has no stride field.
    float transposed[] = {2,1,1,0,5,-2};
    s[1].p = transposed;
    assert(entry(s,5,mode,0,0,NULL,&r) == OK && c2[0] == 15 && c2[1] == -5);
    printf("wrong layout: accepted count=6, C[0,:]=%.0f,%.0f\n", c2[0], c2[1]);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "open: %s\n", dlerror()); return 3; }
    dlerror();
    Entry entry = (Entry)dlsym(lib, argv[2]);
    const char *error = dlerror();
    if (error || !entry) {
        fprintf(stderr, "resolve: %s\n", error ? error : "null entry");
        dlclose(lib);
        return 4;
    }
    for (int i = DIRECT; i <= MIXED; ++i) exercise(entry, i);
    return dlclose(lib) ? 5 : 0;
}
