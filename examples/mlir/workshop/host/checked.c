// The compiler supplies ws_scalar. The host never implements the source program.
#include <inttypes.h>
#include <stdio.h>

int32_t ws_scalar(int32_t flag, int32_t x, int32_t *out);
void reset(void);
int calls(void);
int32_t argument(int index);

int main(void) {
    int32_t flag, x, seed;
    int fields;
    while ((fields = scanf("%" SCNd32 " %" SCNd32 " %" SCNd32,
                           &flag, &x, &seed)) == 3) {
        if (flag != 0 && flag != 1)
            return 2;
        reset();
        int32_t out = seed;
        int32_t status = ws_scalar(flag, x, &out);
        if (calls() > 64) {
            fprintf(stderr, "event limit exceeded at (%" PRId32 ", %" PRId32 ")\n", flag, x);
            return 3;
        }
        printf("%" PRId32 " %" PRId32, status, out);
        for (int i = 0; i < calls(); ++i)
            printf(" %" PRId32, argument(i));
        putchar('\n');
    }
    return fields == EOF && !ferror(stdin) ? 0 : 2;
}
