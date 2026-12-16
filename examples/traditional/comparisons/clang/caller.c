#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <inttypes.h>

extern int32_t shadow(bool, int32_t);
extern int32_t update(bool, int32_t);
extern int32_t choose(bool, int32_t);
extern int32_t early(bool, int32_t);
extern int32_t both(bool, int32_t);
extern int32_t guarded(bool, int32_t);
extern int32_t repeat(int32_t, int32_t);

int32_t outside(int32_t v) {
    printf(" outside(%" PRId32 ")", v);
    return v;
}

static void show(const char *name, int32_t (*f)(bool, int32_t), bool c) {
    printf("%s(%s,10):", name, c ? "true" : "false");
    int32_t result = f(c, 10);
    printf(" return %" PRId32 "\n", result);
}

int main(void) {
    for (int c = 1; c >= 0; --c) {
        show("shadow", shadow, c);
        show("update", update, c);
        show("choose", choose, c);
        show("early", early, c);
        show("both", both, c);
        show("guarded", guarded, c);
    }
    for (int32_t n = 0; n <= 2; ++n)
        printf("repeat(%" PRId32 ",10): return %" PRId32 "\n", n, repeat(n, 10));
}
