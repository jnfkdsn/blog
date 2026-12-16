/* Only call these functions with valid, live, aligned storage. */
int fell(int *a, int *b) {
    int old = a[1];
    b[0] = 7;
    return a[1] < old;
}

int neighbor(int *a) {
    int old = a[1];
    a[0] = 7;
    return a[1] < old;
}

int same(int *a) {
    int old = a[1];
    a[1] = 7;
    return a[1] < old;
}

int cell(int (*a)[5], long i, long j) {
    return a[i][j];
}
