// Only linked to the single-threaded scheduled-trace version.
#include "arrays.c"

void ws_chunk(int64_t start, int64_t valid) {
    printf("chunk %" PRId64 " %" PRId64 "\n", start, valid);
}
