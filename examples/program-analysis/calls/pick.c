/* A fixed training workload and a shifted one. No external inputs. */
#include <stdio.h>
typedef int (*step)(int);
int next(int x) { return x + 1; }
int twice(int x) { return x * 2; }

int apply(step op, int x) { return op(x); }

int main(int argc, char **argv) {
    int hot = argc == 1 ? 97 : 2;
    int sum = 0;
    for (int i = 0; i < 100; ++i)
        sum += apply(i < hot ? next : twice, 5);
    printf("%d\n", sum);
    return 0;
}
