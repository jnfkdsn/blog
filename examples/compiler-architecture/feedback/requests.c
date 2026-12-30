#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef long (*Rule)(long);
extern long A(long);
extern long B(long);
extern long score(int n, Rule const *targets);
static int pos;

void emit(int i) {
  if (i != pos++) abort();
}

int main(int argc, char **argv) {
  if (argc != 2 || (strcmp(argv[1], "A") && strcmp(argv[1], "B"))) return 2;
  int mostly_a = !strcmp(argv[1], "A");
  Rule targets[64];
  long expected = 0;
  for (int i = 0; i < 64; ++i) {
    int use_a = (i != 63) == mostly_a;
    targets[i] = use_a ? A : B;
    expected += (use_a ? 1 : 3) * (2 * i + 1);
  }
  long sum = 0;
  for (int call = 0; call < 100; ++call) {
    pos = 0;
    sum = score(64, targets);
    if (pos != 64 || sum != expected) return 1;
  }
  printf("%s x 63, other x 1: 100 calls, sum %ld, events 0..63 each\n", argv[1], sum);
  return 0;
}
