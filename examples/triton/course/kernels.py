"""Teaching kernels: explicit shape contracts; full programs for course cases."""
import triton
import triton.language as tl


@triton.jit
def softmax_rows(X, Y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + j, j < N, other=-float('inf'))
    e = tl.exp(x - tl.max(x, 0))
    y = e / tl.sum(e, 0)
    tl.store(Y + row * N + j, y, j < N)


@triton.jit
def matmul_tiles(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        kk = start + k
        a = tl.load(A + m[:, None] * K + kk[None, :],
                    (m[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(B + kk[:, None] * N + n[None, :],
                    (kk[:, None] < K) & (n[None, :] < N), other=0)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def attention_rows(Q, K, V, O, S, D: tl.constexpr, BK: tl.constexpr, CAUSAL: tl.constexpr):
    # Single head, contiguous [S,D], D power of two, S > 0.
    row = tl.program_id(0)
    d = tl.arange(0, D)
    j = tl.arange(0, BK)
    q = tl.load(Q + row * D + d).to(tl.float32)
    m = -float('inf')
    l = 0.0
    acc = tl.zeros((D,), tl.float32)
    for start in range(0, S, BK):
        jj = start + j
        k = tl.load(K + jj[:, None] * D + d[None, :], jj[:, None] < S, other=0).to(tl.float32)
        score = tl.sum(q[None, :] * k, 1) * (D ** -0.5)
        valid = jj < S
        if CAUSAL:
            valid = valid & (jj <= row)
        score = tl.where(valid, score, -float('inf'))
        new_m = tl.maximum(m, tl.max(score, 0))
        alpha = tl.exp(m - new_m)
        p = tl.exp(score - new_m)
        v = tl.load(V + jj[:, None] * D + d[None, :], jj[:, None] < S, other=0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        l = l * alpha + tl.sum(p, 0)
        m = new_m
    tl.store(O + row * D + d, acc / l)
