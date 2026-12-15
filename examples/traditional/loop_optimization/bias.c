void add_bias(int *y, const int *x,
              const int *p, int n) {
    for (int i = 0; i < n; ++i)
        y[i] = x[i] + *p;
}

void add_bias_separate(int *restrict y, const int *x, const int *p, int n) {
    for (int i = 0; i < n; ++i)
        y[i] = x[i] + *p;
}
