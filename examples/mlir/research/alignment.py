"""One source, two entry contracts. Run in a fresh process (see tiles.py)."""
import argparse
import re

from tiles import compile_tile, triton


def versions():
    if triton.__version__ != "3.8.0":
        raise RuntimeError("Use Triton 3.8.0 for the recorded PTX comparison")
    wide = compile_tile("normal", True)
    base = compile_tile("fallback", True, aligned_src=False)
    attr = "%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}"
    assert wide.asm["ttir"].count(attr) == 1
    assert wide.asm["ttir"].replace(attr, "%src: !tt.ptr<f32>") == base.asm["ttir"]
    for name, kernel, size, loads in (("normal", wide, 4, 2), ("fallback", base, 1, 8)):
        ir, asm = kernel.asm["ttgir"], kernel.asm["ptx"]
        load, = (line for line in ir.splitlines() if "tt.load " in line)
        label = re.search(r", (#\w+)>", load)[1]
        enc, = (line for line in ir.splitlines() if line.startswith(label + " = "))
        assert f"sizePerThread = [{size}, 1]" in enc
        op = "ld.global.v4.b32" if size == 4 else "ld.global.b32"
        assert asm.count(op) == asm.count("ld.global") == loads
        assert asm.count("st.global.v4.b32") == 2 and ".reqntid 128" in asm
        assert kernel.metadata.num_warps == 4 and kernel.metadata.shared == 4096
        print(name, "read", f"[{size},1]", loads, op, "store 2 st.global.v4.b32")
    return wide, base


def device(wide, base):
    import torch

    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This comparison targets sm_89")
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
    # Keep the same logical values at both addresses. The two views are
    # used in succession; the offset view still has all 1024 elements.
    backing = torch.empty(1025, device="cuda", dtype=torch.float32)
    dst = torch.empty(1024, device="cuda", dtype=torch.float32)
    values = torch.arange(1, 1025, device="cuda", dtype=torch.float32)
    assert backing.data_ptr() % 16 == dst.data_ptr() % 16 == 0
    for offset in (0, 1):
        src = backing[offset:offset+1024]
        src.copy_(values)
        before = src.clone()
        for force_base in ([False, True] if offset == 0 else [False]):
            use_wide = not force_base and src.data_ptr() % 16 == 0
            name, kernel = ("normal", wide) if use_wide else ("fallback", base)
            sample = []
            for cols in range(33):
                dst.fill_(-1)
                kernel[(1, 1, 1)](src, dst, cols)
                expected = values.view(32, 32).T.contiguous()
                expected[:, cols:] = 0
                assert torch.equal(dst, expected.flatten()) and torch.equal(src, before)
                if cols in (2, 3):
                    sample.append(dst[34].item())
            print("src mod 16", src.data_ptr() % 16, "forced" if force_base else "auto",
                  name, "checked 0..32, dst[34] at 2,3:", *sample)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--device", action="store_true", help="also dispatch on the current CUDA device")
    args = p.parse_args()
    kernels = versions()
    if args.device:
        device(*kernels)
