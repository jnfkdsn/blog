"""Generate only the ABI adapter. No tensor arithmetic is performed here."""
import json


def generate(graph):
    values = list(graph["inputs"]) + [s["shape"] for s in graph["steps"]]
    outputs = [values[i] for i in graph["returns"]]
    slots = values + outputs
    text = json.dumps(graph, separators=(",", ":"), sort_keys=True)
    declarations, args, params, specs = [], [], [], []
    for i, shape in enumerate(slots):
        rows, cols = shape if len(shape) == 2 else (shape[0], 1)
        specs.append(f"  {{{len(shape)}, {{{rows}, {cols}}}}}")
        typ = "Mat" if len(shape) == 2 else "Vec"
        extents = f"{{{rows}, {cols}}}, {{{cols}, 1}}" if typ == "Mat" else f"{{{rows}}}, {{1}}"
        params.append(typ + " *")
        declarations.append(f"  {typ} x{i} = {{p[{i}], p[{i}], 0, {extents}}};")
        args.append(f"&x{i}")
    return "\n".join([
        'const char *mt_graph_v1(void) { return ' + json.dumps(text) + '; }',
        f'enum {{ INPUTS={len(graph["inputs"])}, STEPS={len(graph["steps"])}, '
        f'OUTPUTS={len(outputs)}, SLOTS={len(slots)} }};',
        'static const Spec specs[SLOTS] = {', ",\n".join(specs), '};',
        'extern void _mlir_ciface_mt_compute(' + ', '.join(params) + ');',
        'static void call_kernel(float **p) {', *declarations,
        '  _mlir_ciface_mt_compute(' + ', '.join(args) + ');', '}', ''])
