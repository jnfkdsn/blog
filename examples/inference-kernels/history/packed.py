"""Finite BF16 input, V4.1 layouts. Independent scalar byte reader and a two-cache oracle."""
import math
import torch

E4 = torch.float8_e4m3fn
LEVEL = [0., .5, 1., 1.5, 2., 3., 4., 6.]


def pack(rows, bits):
    assert rows.size(-1) == 512 and rows.isfinite().all() and bits in (4,8)
    x = rows.float().reshape(-1,16 if bits == 4 else 32)
    peak = x.abs().amax(1, keepdim=True)
    if bits == 8:
        e = (peak/448).clamp_min(1e-4).log2().ceil()
        data = (x / e.exp2()).to(E4).view(torch.uint8).reshape(-1,512)
        scales = (127+e).byte().view(-1,16)
    else:
        scale = (peak/6).clamp(2**-9,448).to(E4)
        a = x / scale.float()
        # Prefer even codes for exact midpoints.
        mag = a.abs().clamp_max(6)
        index = torch.zeros_like(a, dtype=torch.uint8)
        for i,(lo,hi) in enumerate(zip(LEVEL, LEVEL[1:])):
            mid = (lo+hi)*.5
            index += (mag >= mid) if i%2 else (mag > mid)
        index |= a.signbit().byte() << 3
        data = (index[:, ::2] | (index[:, 1::2] << 4)).reshape(-1,256)
        scales = scale.view(torch.uint8).view(-1,32)
    return torch.cat([data,scales],1)


def e4(byte):
    e, f = (byte>>3)&15, byte&7
    if (e, f) == (15, 7):
        raise ValueError('NaN')
    sign = -1 if byte >= 128 else 1
    return sign*(f*2**-9 if e==0 else (1+f/8)*2**(e-7))


def read(row):
    raw = row.tolist()
    if len(raw)==528:
        return [e4(raw[j])*2.**(raw[512+j//32]-127) for j in range(512)]
    assert len(raw)==288
    out = []
    for j in range(512):
        code = raw[j//2] >> (4*(j%2)) & 15
        out.append((-1 if code>=8 else 1)*LEVEL[code&7]*e4(raw[256+j//16]))
    return out


def translate(positions, pages, page, length):
    valid = [j for j in positions if j!=-1]
    if any(not 0 <= j < length for j in valid) or len(set(valid))!=len(valid):
        raise ValueError('invalid or repeated logical position')
    return [-1 if j==-1 else pages[j//page]*page+j%page for j in positions]


def attend(q, kv, sink):
    z = (kv @ q)/math.sqrt(512)
    p = torch.cat((z,sink.view(1))).softmax(0)
    return p[:-1] @ kv, z.logsumexp(0)


def layout_check():
    # Two packings of the same page: separated data and scales vs. interleaved rows.
    x = torch.full((64,512),448.,dtype=torch.bfloat16)
    x[1,0] = 384.
    rows = pack(x,8)
    old = torch.cat((rows[:,:512].flatten(),rows[:,512:].flatten()))
    assert old.numel() == rows.numel() == 33792
    first = torch.cat((old[:512],old[32768:32784]))
    assert torch.equal(first,rows[0])
    wrong, correct = read(old[:528])[0], read(first)[0]
    assert int(old[512]) == 0x7c and int(old[32768]) == 0x7f
    assert (wrong, correct) == (56.,448.)
    print('page bytes',old.numel(),'channel 0, wrong layout',wrong,'correct',correct)


def study():
    torch.manual_seed(623)
    torch.set_num_threads(1)
    q = torch.randn(512).double()
    sink = torch.tensor(1.5, dtype=torch.float64)
    logical, restored = [], []
    for bits, page, pages, length, ids in [(8,4,[2,0,1],11,[0,7,9,-1]),
                                           (4,2,[0,2,1],5,[0,3,-1])]:
        cache = torch.randn(3*page,512).bfloat16()
        # Include an exact nibble example with scale 1.
        if bits==4:
            cache[0,:16] = 0
            cache[0,:3] = torch.tensor([1.,-1.5,6.])
        buf = pack(cache,bits)
        decoded = torch.tensor([read(x) for x in buf]).bfloat16()
        places = translate(ids,pages,page,length)
        print(bits,'bits, row bytes',buf.size(1),'slots',places,'first byte',hex(int(buf[0,0])))
        layout = [p*page+j for p in pages for j in range(page)]
        valid = [t for t in ids if t>=0]
        logical.append(cache[layout][valid].double())
        selected = decoded[layout][valid].double()
        from_slots = torch.tensor([read(buf[t]) for t in places if t!=-1]).bfloat16().double()
        assert torch.equal(selected,from_slots)
        restored.append(selected)
    raw, quant = torch.cat(logical), torch.cat(restored)
    y, l = attend(q, quant, sink)
    a, z = attend(q, raw, sink)
    print('packed vs original max output change',float((a-y).abs().max()),'LSE without sink',float(l))
    pieces = [attend(q,k,torch.tensor(-math.inf)) for k in restored]
    mass = torch.stack([ell for _,ell in pieces]+[sink]).softmax(0)
    joined = sum(m*w for m,(w,_) in zip(mass,pieces))
    torch.testing.assert_close(joined, y)
    print('merged vs joint max',float((joined-y).abs().max()))
    assert translate([0,-1],[2],4,1) == [8,-1]
    for bad in [[0,0],[0,-2],[0,1]]:
        try:
            translate(bad,[2],4,1)
        except ValueError:
            continue
        raise AssertionError(bad)


if __name__ == '__main__':
    layout_check()
    study()
