/* This translation unit knows only the ABI, not the IR or the compiler. */
#include <assert.h>
#include <limits.h>
#include <stdio.h>

extern void reset_host(void);
extern int error_code(void), n_events(void), event_at(int), aligned(void);
extern int hand_bridge(int);
#ifndef HAND_ONLY
extern int toy_fn_bridge(int), toy_fn_swap(int, int, int);
extern int toy_fn_edge(int *, int, int, int);
extern int probe(int (*fn)(int), int, long);
#endif

static void show(const char *name, int r) {
    assert(aligned());
    printf("%s ", name);
    if (error_code()) printf("error=%d", error_code());
    else printf("result=%d", r);
    printf(" calls");
    for (int i = 0; i < n_events(); ++i) printf(" %d", event_at(i));
    puts("");
}

int main(void) {
    reset_host();
    show("hand", hand_bridge(5));
#ifndef HAND_ONLY
    reset_host();
    show("bridge", toy_fn_bridge(5));
    reset_host();
    show("swap", toy_fn_swap(31, 12, 1));
    int a[] = {41};
    reset_host();
    show("bounds", toy_fn_edge(a, 1, 1, 5));
    assert(error_code() == 1 && n_events() == 0 && a[0] == 41);
    reset_host();
    show("overflow", toy_fn_edge(a, 1, 0, INT_MAX - 1));
    assert(error_code() == 2 && n_events() == 1 && event_at(0) == 7 && a[0] == 41);
    reset_host();
    show("edge", toy_fn_edge(a, 1, 0, 5));
    printf("cell=%d\n", a[0]);
    for (long seed = -9; seed < 100; seed += 50) {
        reset_host();
        assert(probe(toy_fn_bridge, 5, seed) && aligned());
        reset_host();
        assert(probe(toy_fn_bridge, INT_MAX, seed) && error_code() == 2);
    }
    puts("preserved registers OK");
#endif
    return 0;
}
