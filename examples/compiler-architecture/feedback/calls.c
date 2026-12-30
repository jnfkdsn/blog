/* Target implementations and the profiled call site share one compilation unit. */
typedef long (*Rule)(long);
extern void emit(int i);
long A(long k) { return k; }
long B(long k) { return 3 * k; }

long score(int n, Rule const *targets) {
  long s = 0;
  for (int i = 0; i < n; ++i) {
    long k = 2L * i + 1;
    emit(i);
    s += targets[i](k);
  }
  return s;
}
