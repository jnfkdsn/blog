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
      (from === join(root, 'examples/traditional/first') && ['hand.s', 'outside.s', 'probe.s'].includes(entry.name)))) {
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

for (const course of ['shared', 'workloads/decoder', 'language-models/text', 'language-models/transformer', 'language-models/generation', 'language-models/checkpoint', 'compiler_comparison', 'traditional/first', 'traditional/workshop', 'programming-languages/semantics', 'mlir/first', 'mlir/bufferization', 'traditional/loop_optimization', 'tvm', 'pytorch-compiler/inductor', 'triton', 'hardware']) {
  const source = join(root, 'examples', course)
  const target = join(root, 'docs/public/examples', course)
  // Each target is generated exclusively by this script.
  rmSync(target, { recursive: true, force: true })
  copySelected(source, target)
}
console.log(`Published ${count} example and reference files to docs/public/examples`)
// Package only the files selected above. Keep downloads out of the source tree.
rmSync(join(root, 'docs/public/examples/labs'), { recursive: true, force: true })
execFileSync('python3', [join(root, 'scripts/package_labs.py')], { stdio: 'inherit' })
