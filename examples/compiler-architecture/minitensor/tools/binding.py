"""Generate only the ABI adapter. No tensor arithmetic is performed here."""
import json


def generate(graph, scratch=None):
    values = list(graph["inputs"]) + [s["shape"] for s in graph["steps"]]
    outputs = [values[i] for i in graph["returns"]]
    if scratch is None:
        scratch = values[len(graph["inputs"]):]
    slots = graph["inputs"] + scratch + outputs
    text = json.dumps(graph, separators=(",", ":"), sort_keys=True)
    declarations, args, params, specs = [], [], [], []
    for i, shape in enumerate(slots):
        rows, cols = (shape + [1, 1])[:2]  # scalar capacity is one float
        specs.append(f"  {{{len(shape)}, {{{rows}, {cols}}}}}")
        typ = ("Scalar", "Vec", "Mat")[len(shape)]
        extents = ("", f", {{{rows}}}, {{1}}", f", {{{rows}, {cols}}}, {{{cols}, 1}}")[len(shape)]
        params.append(typ + " *")
        declarations.append(f"  {typ} x{i} = {{p[{i}], p[{i}], 0{extents}}};")
        args.append(f"&x{i}")
    return "\n".join([
        'const char *mt_graph_v1(void) { return ' + json.dumps(text) + '; }',
        f'enum {{ INPUTS={len(graph["inputs"])}, STEPS={len(scratch)}, '
        f'OUTPUTS={len(outputs)}, SLOTS={len(slots)} }};',
        'static const Spec specs[SLOTS] = {', ",\n".join(specs), '};',
        'extern void _mlir_ciface_mt_compute(' + ', '.join(params) + ');',
        'static void call_kernel(float **p) {', *declarations,
        '  _mlir_ciface_mt_compute(' + ', '.join(args) + ');', '}', ''])
