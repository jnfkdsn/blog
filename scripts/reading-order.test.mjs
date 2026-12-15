import assert from 'node:assert/strict'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createMarkdownRenderer } from 'vitepress'
import { readBook, writeAliases } from './book.mjs'
import { tokenize } from './search.mjs'
import { buildReadingOrder } from './reading-order.mjs'

const docs = fileURLToPath(new URL('../docs/', import.meta.url))
const md = await createMarkdownRenderer(docs, { highlight: () => '' })

test('Chinese phrases remain searchable alongside IR names and code', () => {
  const title = tokenize('把类型规则写成检查器')
  assert(tokenize('类型规则').every(t => title.includes(t)))
  assert.deepEqual(tokenize('MLIR与C++、scf.if 和 φ'), ['MLIR', '与', 'C++', 'scf', 'if', '和', 'φ'])
  assert.deepEqual(tokenize('控制流图'), ['控制', '制流', '流图'])
})

test('course footers follow the numbered chapters across directories and stop at the end', () => {
  const plans = ['mlir', 'triton'].map(name => 'notes/compile/' + name + '/chapter_plan.md')
  const nav = buildReadingOrder(md, docs, plans)
  const visited = new Set()
  for (const plan of plans) {
    let previous = false
    let page = plan
    while (page) {
      assert(!visited.has(page), 'cycle or shared page: ' + page)
      visited.add(page)
      const { prev, next } = nav.get(page)
      assert.equal(prev && prev.link, previous)
      previous = '/' + page
      page = next && next.link.slice(1)
    }
  }
  assert.equal(visited.size, nav.size)
  const next = page => nav.get('notes/compile/' + page + '.md').next
  assert.equal(next('mlir/chapter_plan').link, '/notes/compile/mlir/core/effects.md')
  assert(!nav.has('book/courses/mlir/representation/from-tree.md'))
  assert.equal(next('mlir/guides/inspecting_ir').link, '/notes/compile/mlir/compiler/transforms/index.md')
  assert.equal(next('mlir/tutorials/first_pass').link, '/notes/compile/mlir/compiler/ir_definition/dialect_basics.md')
  assert.equal(next('mlir/compiler/ir_definition/assembly_format').link, '/notes/compile/mlir/compiler/conversion/operation_conversion.md')
  assert.equal(next('mlir/compiler/conversion/type_conversion').link, '/notes/compile/mlir/tutorials/pipelines/overview.md')
  assert.equal(next('mlir/dialects/affine/domains').link, '/notes/compile/mlir/dialects/affine/loops_analysis.md')
  assert.equal(next('triton/semantics/addresses_masks').link, '/notes/compile/triton/design/algorithm_boundaries.md')
  assert(!nav.has('notes/compile/mlir/tutorials/pipelines/frontend.md'))
  assert(!nav.has('notes/compile/triton/guides/validation.md'))
})

test('only reading entries set footers and invalid chapters identify their source', t => {
  const root = mkdtempSync(join(tmpdir(), 'chapter-plan-'))
  t.after(() => rmSync(root, { recursive: true }))
  mkdirSync(join(root, 'course'))
  writeFileSync(join(root, 'course/a.md'), '# A')
  const build = text => {
    writeFileSync(join(root, 'course/plan.md'), text)
    return buildReadingOrder(md, root, ['course/plan.md'])
  }
  const order = build('1. [A](./a.md) [Optional](./extra.md)\n\n~~~\n1. [A](./a.md)\n~~~')
  assert.equal(order.size, 2)
  assert.equal(order.get('course/a.md').next, false)
  assert.throws(() => build('1. [A](./a)\n2. [A](./a.md)'), /plan.md:2 重复章节/)
  assert.throws(() => build('1. [Missing](./missing.md)'), /plan.md:1 找不到章节/)
  assert.throws(() => build('1. [Other](./../other.md)'), /plan.md:1 请链接本课程/)
  assert.throws(() => build('1. Missing link'), /plan.md:1 编号条目缺少/)
  assert.throws(() => build('[Optional](./a.md)'), /未找到顺读章节/)
})

test('chapter numbers stay distinct from article order and supplementary material', () => {
  const { pages, sidebar } = readBook(docs)
  const order = (slug, names) => {
    const dir = 'book/courses/' + slug + '/'
    const urls = ['/' + dir, ...names.map(n => '/' + dir + n + '.html')]
    const linksOf = node => node.link ? [node.link] : node.items.flatMap(linksOf)
    const links = sidebar['/' + dir].flatMap(linksOf)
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
  order('compilation-principles', ['contract', 'values'])
  assert.match(order('programming-languages', ['evaluation'])[0].entry.text, /^导读/)
})

test('the directory and collapsed chapters only contain published articles', () => {
  const { catalog, pages, sidebar } = readBook(docs)
  const dir = 'book/courses/traditional-compiler/'
  const core = catalog.find(c => c.slug === 'traditional-compiler')
  assert.equal(core.articles, 22)
  assert.equal(core.chapters, 7)
  assert.equal(core.scope, '第 1–7 章')
  assert.equal(catalog.find(c => c.slug === 'workloads').scope, '第 4–5 章选讲')
  assert.equal(core.first.link, pages.get(dir + 'index.md').next.link)
  const five = sidebar['/' + dir].flatMap(g => g.items).find(i => i.text.startsWith('第 5 章'))
  assert.equal(five.collapsed, true)
  assert.equal(five.items.length, 6)
  const lesson = pages.get(dir + 'frontend/typing.md')
  assert.equal(lesson.chapter, '名字解析与类型检查')
  assert.equal(lesson.part, '第 5 章 · 3')
  assert.equal(five.items[2].link, lesson.entry.link)
  assert.equal(catalog.find(c => c.slug === 'workloads').selection, true)
  assert.equal(catalog.find(c => c.slug === 'programming-languages').chapters, 0)
})

test('two paths use one pair of articles and have distinct return destinations', () => {
  const { pages, paths } = readBook(docs)
  const prefix = 'book/courses/workloads/decoder/'
  const [first, last] = ['forward', 'generation'].map(n => prefix + n + '.md')
  for (const [program, name] of [['compiler', 'shapes'], ['infra', 'requests']]) {
    const route = 'book/' + program + '/paths/' + name
    const key = program + '/' + name
    assert.deepEqual(paths.get(route + '.md').lessons, [first, last])
    const branch = file => pages.get(file).routes.find(r => r.key === key)
    assert.equal(branch(first).next.link, pages.get(last).entry.link + '?via=' + key)
    assert.equal(branch(last).next.link, '/' + route + '.html#continue')
  }
  assert.equal(pages.get(first).next, pages.get(last).entry)
  assert.equal(pages.get(last).next, false)
})

test('reject invalid course and route entries', t => {
  const root = mkdtempSync(join(tmpdir(), 'book-'))
  t.after(() => rmSync(root, { recursive: true }))
  const course = join(root, 'book/courses/x')
  const program = join(root, 'book/demo')
  mkdirSync(course, { recursive: true })
  mkdirSync(join(program, 'paths'), { recursive: true })
  writeFileSync(join(program, 'index.md'), '# Demo')
  writeFileSync(join(program, 'curriculum.md'), '# Overview')
  const index = rows => writeFileSync(join(course, 'index.md'),
    '# X\n<!-- chapters -->\n' + rows + '\n<!-- /chapters -->')
  const row = '- [第 1 章　A](./a.md)'
  index(row)
  writeFileSync(join(course, 'a.md'), '# A')
  const path = join(program, 'paths/a.md')
  writeFileSync(path, '# Read\n1. [B](../../courses/x/b.md)\n## Exit {#continue}')
  assert.throws(() => readBook(root), /选读目标/)
  index(row + '\n' + row)
  assert.throws(() => readBook(root), /重复正文/)
  index(row)
  writeFileSync(join(course, 'b.md'), '# B')
  assert.throws(() => readBook(root), /未登记正文/)
})

test('published aliases cannot overwrite an article or point outside the book', t => {
  const root = mkdtempSync(join(tmpdir(), 'aliases-'))
  t.after(() => rmSync(root, { recursive: true }))
  assert.throws(() => writeAliases(root, { 'notes/a.md': 'book/missing.md' }))
  assert.throws(() => writeAliases(root, { '../a.md': 'book/b.md' }))
  mkdirSync(join(root, 'book'))
  writeFileSync(join(root, 'book/b.html'), 'original')
  const aliases = { 'notes/a.md': 'book/b.md' }
  writeAliases(root, aliases)
  assert.throws(() => writeAliases(root, aliases), /冲突/)
})
