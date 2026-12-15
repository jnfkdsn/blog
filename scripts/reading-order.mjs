import { readFileSync, statSync } from 'node:fs'
import { join, posix } from 'node:path'

// A numbered table row (e.g. 8.1) may link several articles in column two.
// A numbered list item names one chapter. Links in its description are optional.
function* numberedEntries(tokens) {
  let row
  for (const token of tokens) {
    const item = token.level === 1 && token.type === 'list_item_open' && token.markup === '.'
    if (token.type === 'tr_open' || item) row = { line: token.map[0] + 1, cells: [] }
    if (!row) continue
    if (token.type === 'inline') row.cells.push(token)
    if (token.type === 'tr_close') {
      if (/^\d+\.\d+$/.test(row.cells[0]?.content)) {
        yield { line: row.line, links: row.cells[1]?.children }
      }
      row = undefined
    } else if (token.type === 'list_item_close' && token.level === 1) {
      yield { line: row.line, links: row.cells[0]?.children, single: true }
      row = undefined
    }
  }
}

export function buildReadingOrder(md, docsDir, plans) {
  const navigation = new Map()
  for (const plan of plans) {
    const source = readFileSync(join(docsDir, plan), 'utf8')
    const folder = posix.dirname(plan)
    const title = md.utils.escapeHtml(source.match(/^# (.+)$/m)?.[1] ?? '阅读顺序')
    const pages = new Map([[plan, { text: title, link: '/' + plan }]])
    for (const { line, links, single } of numberedEntries(md.parse(source, {}))) {
      const at = plan + ':' + line
      if (links?.[0]?.type !== 'link_open') throw new Error(at + ' 编号条目缺少章首链接')
      for (const [i, token] of links.entries()) {
        if (token.type !== 'link_open') continue
        const href = decodeURIComponent(token.attrGet('href'))
        const page = posix.join(folder, href.replace(/\.md$/, '') + '.md')
        if (!href.startsWith('./') || /[?#\\]/.test(href) || !page.startsWith(folder + '/')) {
          throw new Error(at + ' 请链接本课程的完整章节 ' + href)
        }
        if (!statSync(join(docsDir, page), { throwIfNoEntry: false })?.isFile()) {
          throw new Error(at + ' 找不到章节 ' + page)
        }
        if (pages.has(page) || navigation.has(page)) throw new Error(at + ' 重复章节 ' + page)
        const end = links.findIndex((t, j) => j > i && t.type === 'link_close')
        const text = md.renderer.renderInline(links.slice(i + 1, end), md.options, {})
        if (!text.trim()) throw new Error(at + ' 章节链接缺少标题 ' + page)
        pages.set(page, { text, link: '/' + page })
        if (single) break
      }
    }
    if (pages.size === 1) throw new Error(plan + ' 未找到顺读章节')
    const order = [...pages.values()]
    for (const [i, page] of order.entries()) {
      // Explicit false prevents the theme from falling back to a sidebar neighbor.
      navigation.set(page.link.slice(1), { prev: order[i - 1] ?? false, next: order[i + 1] ?? false })
    }
  }
  return navigation
}
