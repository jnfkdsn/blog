#include <stdbool.h>
#include <assert.h>
static int compare(int y) { return y > 10; }
int main(void) {
    int x = 1;
    bool b = x + true;
    _Static_assert(_Generic((x > 10), int:1, default:0), "C relational comparison has type int");
    _Static_assert(_Generic((x + true), int:1, default:0), "C11 x+true has type int");
    _Static_assert(1 + true == 2, "true expands to 1");
    _Static_assert((_Bool)(1 + true) == 1, "nonzero maps to 1");
    if (x) { assert(b && compare(x) == 0 && compare(12) == 1); }
    return 0;
}
