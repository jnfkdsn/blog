"""Optional torch.export example. A tiny direct importer, not torch-mlir."""
from pathlib import Path
import argparse
import torch


class Product(torch.nn.Module):
    def forward(self, a, b):
        return torch.mm(a, b)


def emit(program):
    # Closed teaching fragment: two unlifted inputs, one mm, one output.
    nodes = list(program.graph.nodes)
    if len(nodes) != 4:
        raise ValueError("expected four graph nodes")
    a, b, mm, output = nodes
    if (a.op, b.op, mm.op, output.op) != ("placeholder", "placeholder",
                                            "call_function", "output"):
        raise ValueError("unexpected graph")
    if (mm.target != torch.ops.aten.mm.default or mm.args != (a, b)
            or mm.kwargs or output.args != ((mm,),)
            or tuple(program.graph_signature.user_inputs) != (a.name, b.name)
            or tuple(program.graph_signature.user_outputs) != (mm.name,)):
        raise ValueError("expected inputs in graph order and a single mm result")

    def shape(node):
        t = node.meta["val"]
        if (t.dtype != torch.float32 or t.device.type != "cpu" or t.ndim != 2
                or t.layout != torch.strided or any(type(d) is not int for d in t.shape)):
            raise ValueError("expected a static CPU f32 matrix")
        return tuple(t.shape)

    m, k = shape(a)
    k2, n = shape(b)
    if k != k2 or shape(mm) != (m, n):
        raise ValueError("incompatible dimensions")
    x, y, z = f"tensor<{m}x{k}xf32>", f"tensor<{k}x{n}xf32>", f"tensor<{m}x{n}xf32>"
    return f"""func.func @mm(%a: {x}, %b: {y}) -> {z} {{
  %zero = arith.constant 0.0 : f32
  %t = tensor.empty() : {z}
  %s = linalg.fill ins(%zero : f32) outs(%t : {z}) -> {z}
  %c = linalg.matmul ins(%a, %b : {x}, {y}) outs(%s : {z}) -> {z}
  return %c : {z}
}}
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    a = torch.tensor([[1., -2., 3.], [4., 0., -1.]])
    b = torch.tensor([[2., 0.], [1., 5.], [1., -2.]])
    ep = torch.export.export(Product(), (a, b))
    ir = emit(ep)
    print(ep.graph)
    print(ep.module()(a, b).tolist())
    print(ir, end="")
    if args.compare and ir != (Path(__file__).parent / "inputs/mm.mlir").read_text():
        raise SystemExit("compare graph, input types and importer with inputs/mm.mlir")
