"""Two schedules for the same reduction. Contiguous BF16 Q, K, V; finite valid scores."""
import torch
import triton
import triton.language as tl


@triton.jit
def update(score, value, m, den, num):
    top = tl.maximum(m, tl.max(score, 1))
    # A block of -inf may be the first block. Keep m=-inf but shift by zero.
    shift = tl.where(top == -float("inf"), 0., top)
    p = tl.exp2(score - shift[:, None])
    alpha = tl.exp2(m - shift)
    den = alpha * den + tl.sum(p, 1)
    num = tl.dot(p.to(value.dtype), value, num * alpha[:, None])
    return top, den, num


@triton.jit
def finish(m, den, num):
    safe = tl.where(den > 0., den, 1.)
    return num / safe[:, None], m + tl.log2(safe)


@triton.jit
def prefill(Q, K, V, O, L, rows, length, offset, G: tl.constexpr, D: tl.constexpr,
            M: tl.constexpr, N: tl.constexpr, SKIP: tl.constexpr):
    # One tile of one query head. offset = position of query row 0.
    h = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, D)
    qi = (h * rows + i[:, None]) * D + d[None, :]
    q = tl.load(Q + qi, i[:, None] < rows, 0.)
    m = tl.full((M,), -float("inf"), tl.float32)
    den = tl.zeros((M,), tl.float32)
    num = tl.zeros((M, D), tl.float32)
    end = length
    if SKIP:
        end = tl.minimum(length, tl.maximum(0, offset + (tl.program_id(0) + 1) * M))
    for t in range(0, tl.cdiv(end, N)):
        j = t * N + tl.arange(0, N)
        p = ((h // G) * length + j[:, None]) * D + d[None, :]
        k = tl.load(K + p, j[:, None] < length, 0.)
        v = tl.load(V + p, j[:, None] < length, 0.)
        score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / tl.sqrt(float(D)))
        visible = (j[None, :] <= offset + i[:, None]) & (j[None, :] < length)
        m, den, num = update(tl.where(visible, score, -float("inf")), v, m, den, num)
    out, z = finish(m, den, num)
    tl.store(O + qi, out, i[:, None] < rows)
    tl.store(L + h * rows + i, z, i < rows)


@triton.jit(do_not_specialize=['length', 'parts'])
def chunk(Q, K, V, Out, Z, length, parts, G: tl.constexpr, D: tl.constexpr,
          N: tl.constexpr, DIRECT: tl.constexpr):
    # Flatten B and Hkv. Pack G consecutive query heads, one query per head.
    group, s = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, 16)
    d = tl.arange(0, D)
    r = group * G + i
    q = tl.load(Q + r[:, None]*D + d[None, :], i[:, None] < G, 0.)
    m = tl.full((16,), -float("inf"), tl.float32)
    den = tl.zeros((16,), tl.float32)
    num = tl.zeros((16, D), tl.float32)
    # Balanced in whole tiles, not in tokens. Even empty owners publish a state.
    tiles = tl.cdiv(length, N)
    for t in range(tiles*s//parts, tiles*(s+1)//parts):
        j = t*N + tl.arange(0, N)
        p = (group*length + j[:, None])*D + d[None, :]
        k = tl.load(K + p, j[:, None] < length, 0.)
        v = tl.load(V + p, j[:, None] < length, 0.)
        score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / tl.sqrt(float(D)))
        m, den, num = update(tl.where(j[None, :] < length, score, -float("inf")), v, m, den, num)
    out, z = finish(m, den, num)
    if DIRECT:
        tl.store(Out + r[:, None]*D + d[None, :], out, i[:, None] < G)
    else:
        dest = r*parts + s
        tl.store(Out + dest[:, None]*D + d[None, :], out, i[:, None] < G)
        tl.store(Z + dest, z, i < G)


@triton.jit(do_not_specialize=['parts'])
def combine(Out, Z, Result, parts, D: tl.constexpr, MAX: tl.constexpr):
    r = tl.program_id(0)
    s = tl.arange(0, MAX)
    d = tl.arange(0, D)
    z = tl.load(Z + r*parts + s, s < parts, -float("inf"))
    value = tl.load(Out + (r*parts + s[:, None])*D + d[None, :], s[:, None] < parts, 0.)
    # Nonempty input => at least one segment has finite log-normalizer.
    p = tl.exp2(z - tl.max(z, 0))
    y = tl.sum(value * p[:, None], 0) / tl.sum(p, 0)
    tl.store(Result + r*D + d, y)


class Split:
    """Q [batch,hq,d]; K, V [batch,hkv,length,d]. The caller owns this temporary state."""
    def __init__(self, q, k, v, parts, tile=64):
        b,h,d = q.shape
        _,kv,l,_ = k.shape
        assert 1 <= parts <= 16 and l > 0 and 0 < h//kv <= 16 and h%kv==0
        assert k.shape == v.shape == (b,kv,l,d) and d in (64,128) and tile in (32,64,128)
        assert all(t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q,k,v))
        self.y = torch.empty_like(q)
        self.parts = parts
        self.bytes = 0
        if parts > 1:
            z = torch.empty((b,h,parts),device=q.device,dtype=torch.float32)
            o = torch.empty((*z.shape,d),device=q.device,dtype=torch.float32)
            self.o,self.z = o,z
            self.bytes = z.numel() * (d+1) * 4
            self.last = lambda: combine[(b*h,)](o,z,self.y,parts,d,16,num_warps=1)
        else:
            o,z = self.y,self.y
        self.first = lambda: chunk[(b*kv,parts)](q,k,v,o,z,l,parts,h//kv,d,tile,parts==1,
                                                   num_warps=2,num_stages=2)

    def __call__(self):
        self.first()
        if self.parts > 1:
            self.last()
        return self.y
