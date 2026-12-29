// One process and one linked entry for the entire input stream.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int32_t ws_array(int32_t *a, int64_t a_start, int64_t a_len,
                 int32_t *b, int64_t b_start, int64_t b_len,
                 int32_t n, int32_t *out);
void reset(void);
int calls(void);
int32_t argument(int index);

// Separate from the source language's outside(). Only diagnostic builds use it.
static int32_t route;
static int marks;
void ws_path(int32_t id) {
    if (marks < 2) ++marks;
    route = id;
}

typedef struct { int32_t *base; int64_t length; } Block;
typedef struct { int64_t id, start, length; } View;

static int read_view(View *v, const Block *blocks, int count) {
    if (scanf("%" SCNd64 "%" SCNd64 "%" SCNd64, &v->id, &v->start, &v->length) != 3)
        return 0;
    return v->id >= 0 && v->id < count && v->start >= 0 && v->length >= 0 &&
           v->start <= blocks[v->id].length && v->length <= blocks[v->id].length - v->start;
}

int main(void) {
    int count;
    while (scanf("%d", &count) == 1) {
        if (count != 1 && count != 2) return 2;
        Block blocks[2];
        for (int j = 0; j < count; ++j) {
            Block *p = &blocks[j];
            if (scanf("%" SCNd64, &p->length) != 1 || p->length < 0 || p->length > 1048576)
                return 2;
            p->base = calloc(p->length ? p->length : 1, sizeof(int32_t));
            if (!p->base) return 2;
            for (int64_t i = 0; i < p->length; ++i)
                if (scanf("%" SCNd32, p->base + i) != 1) return 2;
        }
        View a, b;
        int32_t n, seed;
        int repeat;
        if (!read_view(&a, blocks, count) || !read_view(&b, blocks, count) ||
            scanf("%" SCNd32 "%" SCNd32 "%d", &n, &seed, &repeat) != 3 ||
            repeat < 1 || repeat > 16)
            return 2;
        for (int k = 0; k < repeat; ++k) {
            reset();
            marks = route = 0;
            int32_t out = seed;
            int32_t status = ws_array(blocks[a.id].base, a.start, a.length,
                                      blocks[b.id].base, b.start, b.length, n, &out);
            if (calls() > 64) {
                fprintf(stderr, "event limit exceeded\n");
                return 3;
            }
            printf("%" PRId32 " %" PRId32 " %d %" PRId32 " %d",
                   status, out, marks, route, calls());
            for (int i = 0; i < calls(); ++i)
                printf(" %" PRId32, argument(i));
            for (int j = 0; j < count; ++j)
                for (int64_t i = 0; i < blocks[j].length; ++i)
                    printf(" %" PRId32, blocks[j].base[i]);
            putchar('\n');
            fflush(stdout);
        }
        for (int j = 0; j < count; ++j)
            free(blocks[j].base);
    }
    return feof(stdin) && !ferror(stdin) ? 0 : 2;
}
