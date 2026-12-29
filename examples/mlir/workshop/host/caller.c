// The public ABI keeps status separate from the i32 result.
// Labs 1 and 2 only admit successful programs.
#include <inttypes.h>
#include <stdio.h>

int32_t ws_value(int32_t flag, int32_t x);
void reset(void);
int calls(void);
int32_t argument(int index);

int32_t ws_scalar(int32_t flag, int32_t x, int32_t *out) {
    *out = ws_value(flag, x);
    return 0;
}

int main(void) {
    int32_t flag, x, out;
    int fields;
    while ((fields = scanf("%" SCNd32 " %" SCNd32, &flag, &x)) == 2) {
        if (flag != 0 && flag != 1)
            return 2;
        reset();
        int32_t status = ws_scalar(flag, x, &out);
        if (status != 0 || calls() > 64) {
            fprintf(stderr, "status=%" PRId32 " calls=%d\n", status, calls());
            return 3;
        }
        printf("%" PRId32, out);
        for (int i = 0; i < calls(); ++i)
            printf(" %" PRId32, argument(i));
        putchar('\n');
    }
    return fields == EOF && !ferror(stdin) ? 0 : 2;
}
