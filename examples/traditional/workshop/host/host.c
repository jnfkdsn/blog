/* Read one invocation, then print a JSON observation. Only run trusted objects. */
#include <stdint.h>
#include <stdio.h>
#include <inttypes.h>
#include <stdlib.h>

extern int32_t invoke_test(const uint64_t *);
int32_t toy_error, bad_save, bad_align;
static int32_t calls[10000];
static size_t n;

int32_t record_call(int32_t x) {
    if (n >= sizeof calls / sizeof *calls) exit(3);
    calls[n++] = x;
    return x;
}

static void list(int32_t *xs, size_t count) {
    putchar('[');
    for (size_t i = 0; i < count; i++)
        printf("%s%" PRId32, i ? "," : "", xs[i]);
    putchar(']');
}

int main(void) {
    size_t length;
    if (scanf("%zu", &length) != 1 || length > 1048576) return 2;
    int32_t *a = calloc(length + 2, sizeof(*a));
    if (!a) return 2;
    a[0] = 7117;
    a[length + 1] = 8228;
    for (size_t i = 1; i <= length; i++)
        if (scanf("%" SCNd32, &a[i]) != 1) return 2;
    uint64_t args[6] = {0};
    int views = 0;
    for (int k = 0; k < 6; k++) {
        char tag;
        int32_t x;
        if (scanf(" %c%" SCNd32, &tag, &x) != 2) return 2;
        if (tag == 'p') {
            if (x < 0 || (size_t)x > length) return 2;
            args[k] = (uintptr_t)&a[1+x];
            views++;
        } else {
            args[k] = (uint32_t)x;
        }
    }
    int32_t r = invoke_test(args);
    if (bad_save || bad_align || a[0] != 7117 || a[length+1] != 8228) {
        fprintf(stderr, "saved register=%d, stack alignment=%d, guard=%d\n",
                bad_save, bad_align, a[0] != 7117 || a[length+1] != 8228);
        return 1;
    }
    printf("{\"result\":");
    if (!toy_error) printf("%" PRId32, r);
    else if (toy_error == 1) printf("\"bounds\"");
    else if (toy_error == 2) printf("\"overflow\"");
    else return 4;
    printf(",\"calls\":");
    list(calls, n);
    if (views) {
        printf(",\"after\":");
        list(a+1, length);
    }
    puts("}");
    free(a);
    return 0;
}
