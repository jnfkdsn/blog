// The blog builds from published Markdown alone, without the author's workspace.
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { dirname, join, posix } from 'node:path'

const item = (file, text) => ({ text, link: '/' + file.replace(/\/index\.md$/, '/').replace(/\.md$/, '.html') })
const title = (file, source) => {
  const name = source.match(/^# (.+)$/m)?.[1]
  if (!name) throw new Error('缺少标题 ' + file)
  return name
}

// Only the marked list defines an order. Supplemental reading stays outside it.
export function readBook(docs) {
  const read = file => readFileSync(join(docs, file), 'utf8')
  const dirs = root => readdirSync(join(docs, root), { withFileTypes: true })
    .filter(dir => dir.isDirectory()).map(dir => dir.name).sort()
  const catalog = []
  const pages = new Map()
  const paths = new Map()
  const sidebar = {}
  const shelf = { text: '教材', items: [
    item('book/courses/index.md', '课程目录'), item('book/index.md', '学习路线'),
  ] }
  const labs = { text: '实验中心', items: [
    item('book/labs/index.md', '按课程选实验'),
    item('book/labs/traditional.md', '教学编译器项目'),
    item('book/labs/graph.md', '从自己的控制流图到 SSA'),
    item('book/labs/delivery.md', '从 SSA 到可以调用的目标文件'),
    item('book/labs/mlir.md', 'MLIR 实验 1 · 从绑定树到原生调用'),
    item('book/labs/mlir-pass.md', 'MLIR 实验 2 · 条件赋值的识别与改写'),
    item('book/labs/artifacts.md', '编译产物对读'),
  ] }
  const hasLabs = existsSync(join(docs, 'book/labs/index.md'))
  if (hasLabs) shelf.items.push(item('book/labs/index.md', '实验中心'))
  const common = shelf.items.slice()
  for (const slug of dirs('book/courses')) {
    const folder = 'book/courses/' + slug + '/'
    const index = folder + 'index.md'
    const source = read(index)
    const metadata = source.match(/^---\r?\n([\s\S]*?)\r?\n---/)?.[1] ?? ''
    const course = item(index, title(index, source))
    const sequence = [index]
    const groups = []
    const sections = [...source.matchAll(/<!-- chapters -->([\s\S]*?)<!-- \/chapters -->/g)]
    if (sections.length !== 1) throw new Error(index + ' 需要一份正文清单')
    let group, chapter
    const lessons = []
    const numbers = new Set()
    for (const line of sections[0][1].split('\n')) {
      if (!line.trim() || /^<span id="[^"]+"><\/span>$/.test(line)) continue
      if (/^###? /.test(line)) {
        group = { text: line.replace(/^###? /, ''), items: [], collapsed: false }
        groups.push(group)
        chapter = undefined
        continue
      }
      const heading = line.match(/^<!-- chapter (\d+) (.+) -->$/)
      if (heading) {
        chapter = { number: heading[1], text: heading[2], items: [] }
        continue
      }
      const match = line.match(/^- \[([^\]]+)\]\(\.\/([a-zA-Z0-9_/-]+\.md)\)/)
      if (!match) throw new Error(index + ' 无法识别正文 ' + line)
      const [, label, target] = match
      const file = folder + target
      if (pages.has(file) || file === index) throw new Error('重复正文 ' + file)
      if (!label.endsWith('　' + title(file, read(file)))) throw new Error('核对文章标题 ' + file)
      if (!group) {
        group = { text: '当前可读', items: [] }
        groups.push(group)
      }
      const entry = item(file, label)
      const [part, ...rest] = label.split('　')
      const name = rest.join('　')
      const number = part.match(/^第 (\d+) 章/)?.[1]
      if (number) numbers.add(number)
      const split = part.match(/ · (\d+)$/)
      if (split && chapter) {
        if (number !== chapter.number || Number(split[1]) !== chapter.items.length + 1) {
          throw new Error(index + ' 章号或篇次不连续 ' + label)
        }
        if (!chapter.items.length) group.items.push({
          text: '第 ' + number + ' 章　' + chapter.text, collapsed: true, items: chapter.items
        })
        chapter.items.push(item(file, number + '.' + split[1] + '　' + name))
      } else {
        chapter = undefined
        group.items.push(entry)
      }
      lessons.push(entry)
      pages.set(file, { entry, course, part, chapter: chapter?.text, routes: [] })
      sequence.push(file)
    }
    if (sequence.length < 2) throw new Error(index + ' 没有正文')
    const files = readdirSync(join(docs, folder), { recursive: true })
    for (const file of files) {
      if (file.endsWith('.md') && !sequence.includes(folder + file.replaceAll('\\', '/'))) {
        throw new Error('未登记正文 ' + folder + file)
      }
    }
    const selection = lessons.every(l => l.text.includes('章选讲　'))
    const chapterNumbers = [...numbers]
    const singleRange = chapterNumbers.every((n, i) => Number(n) === Number(chapterNumbers[0]) + i)
    const chapterLabel = !numbers.size ? '导读' : singleRange
      ? '第 ' + (numbers.size === 1 ? chapterNumbers[0] : chapterNumbers[0] + '–' + chapterNumbers.at(-1)) + ' 章'
      : numbers.size + ' 章'
    const summary = {
      ...course, slug, first: lessons[0], articles: lessons.length, chapters: numbers.size,
      area: metadata.match(/^area: (.+)$/m)?.[1] ?? '其他课程',
      description: metadata.match(/^description: (.+)$/m)?.[1] ?? '',
      selection, scope: chapterLabel + (selection ? '选讲' : ''),
    }
    const order = Number(metadata.match(/^order: (\d+)$/m)?.[1] ?? 999)
    catalog.push({ ...summary, lessons, order })
    pages.set(index, { entry: course, summary })
    for (const [i, file] of sequence.entries()) {
      const page = pages.get(file)
      page.prev = pages.get(sequence[i - 1])?.entry ?? false
      page.next = pages.get(sequence[i + 1])?.entry ?? false
    }
    sidebar['/' + folder] = [{ text: '本课', items: [course] }, ...groups, shelf]
  }

  // A route selects lessons across courses and ends back in its own discussion.
  const programs = []
  for (const slug of dirs('book').filter(d => d !== 'courses' && d !== 'labs')) {
    const folder = 'book/' + slug + '/'
    const name = title(folder, read(folder + 'index.md'))
    const home = item(folder + 'index.md', name)
    shelf.items.push(home)
    read(folder + 'curriculum.md')
    const program = { text: name, items: [item(folder + 'index.md', '方向首页'),
      item(folder + 'curriculum.md', '课程与范围')] }
    const dir = folder + 'paths'
    if (existsSync(join(docs, dir))) {
      for (const path of readdirSync(join(docs, dir)).filter(p => p.endsWith('.md')).sort()) {
        const file = dir + '/' + path
        const source = read(file)
        const route = item(file, title(file, source))
        const key = slug + '/' + path.slice(0, -3)
        const [intro, continuation] = source.split(/^## .+ \{#continue\}$/m)
        const lessons = [...intro.matchAll(/^\d+\. \[[^\]]+\]\(([^)]+)\)/gm)]
          .map(m => posix.join(dir, m[1]))
        if (!lessons.length || continuation === undefined || new Set(lessons).size !== lessons.length) {
          throw new Error(file + ' 需要不重复的选读顺序和返回位置')
        }
        for (const target of lessons) {
          if (!pages.get(target)?.course) throw new Error(file + ' 选读目标不在正文中 ' + target)
        }
        for (const [i, lesson] of lessons.entries()) {
          const next = pages.get(lessons[i + 1])?.entry
          pages.get(lesson).routes.push({
            key, route, program: name, position: i + 1, total: lessons.length,
            next: next ? { text: next.text, link: next.link + '?via=' + key }
              : { text: '回到 ' + name + ' 继续读', link: route.link + '#continue' },
          })
        }
        paths.set(file, { key, lessons })
        program.items.push(route)
      }
    }
    programs.push(program)
  }
  catalog.sort((a, b) => a.order - b.order)
  const list = { text: '按课程阅读', items: catalog.map(({ text, link }) => ({ text, link })) }
  // Never repeat a direction's home in the same sidebar or imply that all
  // courses in the library are prerequisites for every direction.
  sidebar['/book/'] = [{ ...shelf, items: common }, ...programs, list]
  if (hasLabs) sidebar['/book/labs/'] = [labs, list, ...programs]
  for (const program of programs) {
    const home = program.items[0].link
    sidebar[home] = [program, { ...shelf, items: shelf.items.filter(link => link.link !== home) }]
  }
  return { sidebar, pages, paths, shelf, list, catalog }
}

// Only the reading and curriculum directories need this index. Keep the small lesson entries shared
// by sidebars, home cards and next/previous links free of search data.
export function buildDirectory(md, docs, library) {
  return library.catalog.map(course => ({
    ...course,
    lessons: course.lessons.map(entry => {
      const file = entry.link.slice(1).replace(/\.html$/, '.md')
      const raw = readFileSync(join(docs, file), 'utf8')
      const meta = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n/)
      const description = meta?.[1].match(/^description: (.+)$/m)?.[1] ?? ''
      const keywords = meta?.[1].match(/^keywords: (.+)$/m)?.[1].split('、').map(k => k.trim()) ?? []
      // Use VitePress's own ids, including explicit anchors on renamed
      // sections. A line starting with # inside a source listing is not a title.
      const tokens = md.parse(raw.slice(meta?.[0].length ?? 0), { path: join(docs, file), relativePath: file })
      const sections = []
      for (const [i, token] of tokens.entries()) {
        if (token.type !== 'heading_open' || !['h2', 'h3'].includes(token.tag)) continue
        const id = token.attrGet('id')
        const text = tokens[i + 1].children.filter(t => t.type === 'text' || t.type === 'code_inline')
          .map(t => t.content).join('').trim()
        if (!id || !text) throw new Error('无法定位页内小节 ' + file)
        sections.push({ text, id })
      }
      return { ...entry, chapter: library.pages.get(file).chapter, description, keywords, sections }
    })
  }))
}

// Static hosts need old .html paths. These files stay out of Markdown, the
// table of contents and the search index. Keep both query and fragment.
export function writeAliases(dist, aliases) {
  for (const [old, current] of Object.entries(aliases)) {
    if (![old, current].every(s => /^(?:[a-z0-9_-]+\/)+[a-z0-9_-]+\.md$/.test(s))) {
      throw new Error('非站内路径 ' + old)
    }
    const file = join(dist, old.replace(/\.md$/, '.html'))
    const dest = join(dist, current.replace(/\.md$/, '.html'))
    if (!existsSync(dest) || existsSync(file)) throw new Error('迁移目标缺失或原地址冲突 ' + old)
    const href = posix.relative(posix.dirname(old), current).replace(/\.md$/, '.html')
    mkdirSync(dirname(file), { recursive: true })
    writeFileSync(file, '<!doctype html><html lang="zh-CN"><meta charset="utf-8">' +
      '<meta name="robots" content="noindex"><title>打开教材</title>' +
      '<script>location.replace(' + JSON.stringify(href) + '+location.search+location.hash)</script>' +
      '<a href="' + href + '">打开教材</a></html>\n')
  }
}
