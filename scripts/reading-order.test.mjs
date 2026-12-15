import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { readBook } from './book.mjs'

const docs = fileURLToPath(new URL('../docs/', import.meta.url))

test('chapter numbers stay distinct from article order and supplementary material', () => {
  const { pages, sidebar } = readBook(docs)
  const order = (slug, names) => {
    const dir = 'book/courses/' + slug + '/'
    const urls = ['/' + dir, ...names.map(n => '/' + dir + n + '.html')]
    const links = sidebar['/' + dir].flatMap(group => group.items.map(item => item.link))
    const articles = ['index', ...names].map(name => pages.get(dir + name + '.md'))
    for (const [i, page] of articles.entries()) {
      assert.equal(links[i], urls[i])
      assert.equal(links.filter(link => link === urls[i]).length, 1)
      assert.equal(page.prev && page.prev.link, urls[i - 1] ?? false)
      assert.equal(page.next && page.next.link, urls[i + 1] ?? false)
    }
    return articles.slice(1)
  }
  const core = order('traditional-compiler', ['frontend/source-to-function',
    'frontend/tokens', 'frontend/automata', 'frontend/scanner',
    'frontend/prediction', 'frontend/descent', 'frontend/binding-power', 'frontend/diagnostics',
    'frontend/handles', 'frontend/lr-table', 'frontend/viable-prefix', 'frontend/lookahead', 'frontend/lr-errors',
    'frontend/names-and-types', 'frontend/function-signatures', 'frontend/typing',
    'frontend/places', 'frontend/conversions', 'frontend/fallthrough',
    'control-flow/expressions', 'control-flow/from-tree', 'control-flow/ssa'])
  assert.deepEqual(core.map(p => p.entry.text.split('　')[0]),
    ['第 1 章', '第 2 章 · 1', '第 2 章 · 2', '第 2 章 · 3',
     '第 3 章 · 1', '第 3 章 · 2', '第 3 章 · 3', '第 3 章 · 4',
     '第 4 章 · 1', '第 4 章 · 2', '第 4 章 · 3', '第 4 章 · 4', '第 4 章 · 5',
     '第 5 章 · 1', '第 5 章 · 2', '第 5 章 · 3', '第 5 章 · 4', '第 5 章 · 5', '第 5 章 · 6',
     '第 6 章 · 1', '第 6 章 · 2', '第 7 章'])
  order('mlir', ['representations', 'ir-model', 'building-ir', 'values-ssa', 'region-results',
    'loop-carried-values', 'symbols', 'from-tree', 'structured', 'source-to-cpu'].map(n => 'representation/' + n))
  assert(!pages.has('notes/compile/mlir/core/effects.md'))
})
