"""Small Mamba-1 mixer with generated parameters and two equivalent schedules."""
import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(26)
    t, model, width, memory, taps, rank = 9, 4, 6, 3, 4, 2
    def weight(*shape):
        return .45*torch.randn(*shape)
    x, z = (torch.randn(t,model) @ weight(model,2*width)).chunk(2, dim=-1)
    filt, bias = weight(width,taps), weight(width)
    proj, dt, offset = weight(width,rank+2*memory), weight(rank,width), weight(width)
    rates, d, out = weight(width,memory).exp(), weight(width), weight(width,model)

    def coefficients(u):
        code,b,c = (u @ proj).split((rank,memory,memory), dim=-1)
        delta = F.softplus(code @ dt + offset)
        return (-delta[...,None]*rates).exp(), (delta*u)[...,None]*b[...,None,:], c

    # Compute all local features at once, then expand every transition product.
    u = F.conv1d(x.T[None],filt[:,None],bias,padding=taps-1,groups=width)[0,:,:t].T
    u = F.silu(u)
    a,b,c = coefficients(u)
    expanded = []
    for i in range(t):
        h = sum(b[j]*a[j+1:i+1].prod(0) for j in range(i+1))
        expanded.append(h @ c[i])
    reference = (torch.stack(expanded)+d*u)*F.silu(z) @ out

    def steps(start, stop, past, h):
        rows = []
        for i in range(start,stop):
            past = torch.cat((past[1:],x[i:i+1]))
            local = F.silu((past.T*filt).sum(-1)+bias)
            a_i,b_i,c_i = coefficients(local)
            h = a_i*h + b_i
            rows.append(((h @ c_i + d*local)*F.silu(z[i])) @ out)
        return torch.stack(rows), past, h

    front, past, h = steps(0,5,x.new_zeros(taps,width),x.new_zeros(width,memory))
    torch.testing.assert_close(front,reference[:5])
    for label,buf,state in (("keep",past,h), ("zero local",0*past,h), ("zero long",past,0*h)):
        end,_,_ = steps(5,t,buf,state)
        gap = (reference[5:]-end).abs().amax(1)
        print(label, "row errors", [f"{x:.6g}" for x in gap])
        if label == "keep":
            torch.testing.assert_close(end,reference[5:])
        else:
            assert gap[0] > 1e-5


if __name__ == "__main__":
    main()
