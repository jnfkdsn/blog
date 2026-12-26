"""Compare attention decompositions layer by layer on identical Q, K, V."""

import sys
from pathlib import Path

import torch
from capture_dense import REV, Forward, Group, fill, load, tokens
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from trial_files import save


@torch.inference_mode()
def main(folder, out):
    net = load(folder)
    h = 2176
    g = Group.allocate(net, tokens(0, 8, h + 1))
    report = dict(
        revision=REV,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        history=h,
        layers=[],
    )
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        fill(net, g, h, 256)
        step = Forward([(g, h, h + 1)])
        gold = step(net)

        def probe(layer, q, k, v):
            keys, values = g.store[layer].unbind()
            keys[:, :, h].copy_(k)
            values[:, :, h].copy_(v)

            def part(lo, hi):
                return F.scaled_dot_product_attention(
                    q[lo:hi, :, None, :], keys[lo:hi], values[lo:hi], enable_gqa=True
                )

            same = part(0, 8)
            assert torch.equal(same, part(0, 8))
            split = torch.cat([part(0, 4), part(4, 8)])
            delta = same.float() - split.float()
            report["layers"].append(
                dict(
                    layer=layer,
                    changed=int(delta.count_nonzero()),
                    max_abs=float(delta.abs().max()),
                )
            )
            # Continue with the unsplit value so both probes always see the same input.
            return same.reshape(8, -1)

        trial = Forward([(g, h, h + 1)], paged=probe)(net)
        assert torch.equal(gold, trial) and len(report["layers"]) == 32
    save(out, report)
    print(report["layers"][0], sum(x["changed"] > 0 for x in report["layers"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
