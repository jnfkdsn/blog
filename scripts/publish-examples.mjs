// Publish the course's source and selected results, never local runs or caches.
import { copyFileSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const excluded = new Set(['runs', '__pycache__', 'node_modules'])
const extensions = new Set([
  '.py', '.c', '.cpp', '.toy', '.ll', '.txt', '.json', '.svg', '.png', '.mlir',
  '.cu', '.csv', '.ttir', '.ttgir', '.llir', '.ptx', '.md',
])
let count = 0

function copySelected(from, to) {
  for (const entry of readdirSync(from, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || excluded.has(entry.name)) continue
    const src = join(from, entry.name)
    // Standalone experiment READMEs are downloadable text, outside site routing.
    const dst = join(to, entry.name.endsWith('.md') ? `${entry.name}.txt` : entry.name)
    if (entry.isDirectory()) copySelected(src, dst)
    else if (entry.isFile() && (extensions.has(extname(entry.name)) ||
      (from === join(root, 'examples/computer-architecture/processor/rtl') && extname(entry.name) === '.sv') ||
      (from === join(root, 'examples/computer-architecture/processor/tests') && ['bench.sv', 'cpu.sv'].includes(entry.name)) ||
      (from === join(root, 'examples/computer-architecture/processor/images') && extname(entry.name) === '.s') ||
      (from === join(root, 'examples/compiler-architecture/minitensor/include/mt') && ['.h', '.td'].includes(extname(entry.name))) ||
      (from === join(root, 'examples/compiler-architecture/minitensor/runtime') && ['mt.h', 'frame.h', 'history.h'].includes(entry.name)) ||
      (src === join(root, 'examples/compiler-architecture/execution/pair.h')) ||
      (from === join(root, 'examples/mlir/scalar-compiler/dialect') && ['.h', '.td', '.pdll'].includes(extname(entry.name))) ||
      (src === join(root, 'examples/mlir/tensor-compiler/structured/Lesson.td')) ||
      (src === join(root, 'examples/mlir/tensor-compiler/scheduling/Schedule.td')) ||
      (from === join(root, 'examples/mlir/tools') && ['.h', '.td'].includes(extname(entry.name))) ||
      (from === join(root, 'examples/mlir/tensor-compiler/vectors/results') &&
        ['scalar.s', 'auto.s', 'masked.s', 'split.s', 'vl.s', 'round.s'].includes(entry.name)) ||
      (src === join(root, 'examples/program-analysis/placement/llvm.sh')) ||
      (src === join(root, 'examples/program-analysis/memory/compare.sh')) ||
      (from === join(root, 'examples/program-analysis/placement/results') && ['lift.s', 'scale2.s'].includes(entry.name)) ||
      (src === join(root, 'examples/traditional/workshop/host/caller.s')) ||
      (from === join(root, 'examples/traditional/runtime') && ['hand.s', 'outside.s', 'probe.s'].includes(entry.name)))) {
      mkdirSync(dirname(dst), { recursive: true })
      if (extname(entry.name) === '.md') {
        // A plain-text download may have no charset header. Only the display
        // copy of Markdown needs a UTF-8 signature. Code and logs stay exact.
        const text = readFileSync(src, 'utf8')
        writeFileSync(dst, /^\uFEFF|^[\x00-\x7f]*$/.test(text) ? text : '\uFEFF' + text)
      } else {
        copyFileSync(src, dst)
      }
      count++
    }
  }
}

// Only these public projects are copied. Clean obsolete paths when changing the layout.
const output = join(root, 'docs/public/examples')
rmSync(output, { recursive: true, force: true })
for (const course of [
  'computer-architecture/processor',
  'compiler-architecture',
  'workloads/decoder', 'language-models/text', 'language-models/transformer',
  'language-models/generation', 'language-models/checkpoint', 'language-models/history', 'language-models/recurrence', 'language-models/experts',
  'language-models/depth', 'language-models/prediction', 'language-models/multimodal', 'language-models/deepseek',
  'language-models/research', 'shared',
  'inference-kernels',
  'inference-optimization',
  'vllm',
  'distributed-inference',
  'inference-systems',
  'tensor-algebra/coordinates', 'tensor-algebra/reconstruction', 'tensor-algebra/products', 'tensor-algebra/contractions', 'tensor-algebra/algebras',
  'compilation-principles/labs', 'compilation-principles/graphs', 'compilation-principles/tensors',
  'compilation-principles/transform', 'compilation-principles/schedules',
  'compilation-principles/storage', 'compilation-principles/versions',
  'compilation-principles/state', 'compilation-principles/selection',
  'traditional', 'programming-languages/semantics', 'program-analysis/dataflow', 'program-analysis/abstract', 'program-analysis/sparse', 'program-analysis/placement', 'program-analysis/memory', 'program-analysis/calls', 'program-analysis/precision', 'program-analysis/project',
  'mlir/workshop',
  'mlir/ir-construction', 'mlir/scalar-compiler', 'mlir/tensor-compiler/structured', 'mlir/tensor-compiler/buffers', 'mlir/tensor-compiler/scheduling', 'mlir/tensor-compiler/vectors', 'mlir/tensor-compiler/device', 'mlir/tools', 'mlir/domains', 'mlir/research', 'mlir/kernels', 'mlir/bufferization', 'tvm', 'pytorch-compiler/inductor',
  'triton', 'hardware', 'environments',
]) {
  copySelected(join(root, 'examples', course), join(output, course))
}
console.log(`Published ${count} example and reference files to docs/public/examples`)
// Package only the files selected above. Keep downloads out of the source tree.
execFileSync('python3', [join(root, 'scripts/package_labs.py')], { stdio: 'inherit' })
