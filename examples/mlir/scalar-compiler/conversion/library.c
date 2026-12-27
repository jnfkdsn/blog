#include <stdint.h>

int32_t clip99(int32_t x)  { return x < -4 ? -4 : (x > 99  ? 99  : x); }
int32_t clip100(int32_t x) { return x < -4 ? -4 : (x > 100 ? 100 : x); }
