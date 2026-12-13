// Publish the course's source and selected results, never local runs or caches.
import { copyFileSync, mkdirSync, readdirSync, rmSync } from 'node:fs'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const excluded = new Set(['runs', '__pycache__', 'node_modules'])
const extensions = new Set([
  '.py', '.c', '.ll', '.txt', '.json', '.svg', '.png', '.mlir',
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
    else if (entry.isFile() && extensions.has(extname(entry.name))) {
      mkdirSync(dirname(dst), { recursive: true })
      copyFileSync(src, dst)
      count++
    }
  }
}

for (const course of ['compiler_comparison', 'tvm', 'pytorch-compiler/inductor']) {
  const source = join(root, 'examples', course)
  const target = join(root, 'docs/public/examples', course)
  // Each target is generated exclusively by this script.
  rmSync(target, { recursive: true, force: true })
  copySelected(source, target)
}
console.log(`Published ${count} example and reference files to docs/public/examples`)
