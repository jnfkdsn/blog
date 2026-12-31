import { readFileSync } from 'node:fs'
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitepress'
import * as sfc from 'vue/compiler-sfc'
import { withSidebar } from 'vitepress-sidebar'
import { readBook, buildDirectory, writeAliases } from '../../scripts/book.mjs'
import { labRoutes } from '../../scripts/lab-pages.mjs'
import { tokenize } from '../../scripts/search.mjs'
import { outlineSearchHtml } from '../../scripts/outline-search.mjs'
import aliases from '../../scripts/book-aliases.json'
import { buildReadingOrder } from '../../scripts/reading-order.mjs'

// Keep course source downloads as static files in links and the client router.
process.env.VITE_EXTRA_EXTENSIONS = [process.env.VITE_EXTRA_EXTENSIONS, 'py', 'c', 'cpp', 'h', 's', 'sv', 'sh', 'toy', 'll', 'mlir', 'td', 'pdll', 'cu', 'ttir', 'ttgir', 'llir', 'ptx', 'csv'].filter(Boolean).join(',')

const examplesDir = fileURLToPath(new URL('../../examples/', import.meta.url))
const pytorchSourcesDir = fileURLToPath(new URL('../../.sources/pytorch/', import.meta.url))
const docsDir = fileURLToPath(new URL('../', import.meta.url))
const library = readBook(docsDir)
let directory: ReturnType<typeof buildDirectory>
const docPath = (path: string) => relative(docsDir, path).split(sep).join('/')
let readingOrder: ReturnType<typeof buildReadingOrder>

// plugin-vue caches every page descriptor, including the template trees
// for highlighted code and rendered math. Only code generation needs the AST.
const pageTemplates = new Map<string, sfc.SFCTemplateBlock>()
const pageCompiler: typeof sfc = {
  ...sfc,
  parse(source, options) {
    const result = sfc.parse(source, options)
    const { filename, template } = result.descriptor
    if (filename.endsWith('.md') && template) pageTemplates.set(filename, template)
    return result
  },
}

const vitePressConfig = defineConfig({
  base: '/blog/',
  metaChunk: true,
  vue: process.env.NODE_ENV === 'production' ? { compiler: pageCompiler } : {},
  vite: {
    plugins: [{
      name: 'release-page-asts',
      apply: 'build',
      enforce: 'post',
      transform(_code, id) {
        const template = pageTemplates.get(id)
        if (template) {
          delete template.ast
          pageTemplates.delete(id)
        }
      },
      buildEnd() {
        // SSR must parse fresh templates after the client build.
        pageTemplates.clear()
        sfc.parseCache.clear()
      },
    }],
  },
  title: 'AI 系统教材',
  description: '编译器、深度学习系统与计算机体系结构教材',
  lang: 'zh-CN',
  head: [['link', { rel: 'icon', type: 'image/svg+xml', href: '/blog/bookmark.svg' }]],
  // Browsers can block site storage. Keep the theme switch usable in memory.
  appearance: {
    storage: {
      getItem(key) { try { return localStorage.getItem(key) } catch { return null } },
      setItem(key, value) { try { localStorage.setItem(key, value) } catch {} },
      removeItem(key) { try { localStorage.removeItem(key) } catch {} },
    },
  },
  transformHead({ head }) {
    // The pre-paint script runs before the theme has mounted its storage adapter.
    const i = head.findIndex(([tag, attrs]) => tag === 'script' && attrs.id === 'check-dark-mode')
    if (i >= 0) head[i] = ['script', head[i][1], `try{${head[i][2]}}catch{if(matchMedia('(prefers-color-scheme: dark)').matches)document.documentElement.classList.add('dark')}`]
  },
  buildEnd({ outDir }) { writeAliases(outDir, aliases) },
  transformPageData({ relativePath, frontmatter }) {
    if (relativePath === 'index.md') {
      frontmatter.cards = (frontmatter.featured ?? []).map((slug: string) => {
        const course = library.catalog.find(c => c.slug === slug)
        if (!course) throw new Error('精选课程缺少正文 ' + slug)
        const { lessons, ...card } = course
        return card
      })
    }
    if (relativePath.startsWith('book/')) {
      if (relativePath === 'book/courses/index.md' || relativePath === 'book/compiler/curriculum.md') frontmatter.catalog = directory
      const lesson = library.pages.get(relativePath)
      frontmatter.prev = lesson?.prev ?? false
      frontmatter.next = lesson?.next ?? false
      if (lesson && !lesson.course) {
        frontmatter.pageClass = [frontmatter.pageClass, 'course-contents'].filter(Boolean).join(' ')
        frontmatter.summary = lesson.summary
      }
      if (lesson?.course) {
        frontmatter.pageClass = [frontmatter.pageClass, 'course-lesson'].filter(Boolean).join(' ')
        frontmatter.part = lesson.part
        frontmatter.chapter = lesson.chapter
        frontmatter.article = lesson.entry
        frontmatter.course = lesson.course
        frontmatter.routes = lesson.routes
      } else if (!lesson && !frontmatter.layout) {
        frontmatter.pageClass = [frontmatter.pageClass, 'book-guide'].filter(Boolean).join(' ')
      }
      return
    }
    const pager = readingOrder.get(relativePath)
    if (pager) {
      // A plan may link back to its course's front page.
      frontmatter.prev = pager.prev || frontmatter.prev || false
      frontmatter.next = pager.next
    }
  },
  markdown: {
    // Use $...$ / $$...$$; formulas are rendered into static SVG at build time.
    math: true,
    config(md) {
      // Only style published lessons. Supplementary lists on the same page stay prose.
      md.core.ruler.push('course-index', state => {
        if (!state.src.includes('<!-- chapters -->')) return
        let listing = false
        for (const token of state.tokens) {
          if (token.type === 'html_block') {
            const marker = token.content.trim()
            if (marker === '<!-- chapters -->') listing = true
            if (marker === '<!-- /chapters -->') listing = false
            const chapter = listing && marker.match(/^<!-- chapter (\d+) (.+) -->$/)
            if (chapter) {
              const name = md.utils.escapeHtml(chapter[2])
              token.content = `<p class="chapter-heading" v-pre>第 ${chapter[1]} 章　${name}</p>\n`
            }
          }
          if (listing && token.type === 'bullet_list_open') token.attrJoin('class', 'chapter-list')
          if (listing && token.type === 'inline' && token.children) {
            // The summary moves to its own line on the site, but stays inline in editors.
            const end = token.children.findIndex(child => child.type === 'link_close')
            const summary = token.children[end + 1]
            if (end >= 0 && summary?.type === 'text') summary.content = summary.content.trimStart()
          }
        }
      })
      directory ??= buildDirectory(md, docsDir, library)
      readingOrder = buildReadingOrder(md, docsDir, [
        'notes/compile/mlir/chapter_plan.md',
        'notes/compile/triton/chapter_plan.md',
      ])
      const renderLink = md.renderer.rules.link_open!
      md.renderer.rules.link_open = (tokens, idx, options, env, renderer) => {
        const token = tokens[idx]
        const href = token.attrGet('href')
        // Markdown links open the source in editors; VitePress serves the
        // selected copies created by scripts/publish-examples.mjs.
        if (env.path && href && /^\.\.?\//.test(href)) {
          const [, path, suffix = ''] = href.match(/^([^?#]*)([?#].*)?$/)!
          const target = resolve(dirname(env.path), decodeURIComponent(path))
          // Keep repository links usable in editors. Only a route entry
          // opts the web reader into the corresponding return path.
          const pathInfo = library.paths.get(docPath(env.path))
          if (pathInfo && !suffix && pathInfo.lessons.includes(docPath(target))) {
            token.attrSet('href', href + '?via=' + pathInfo.key)
          }
          // The source need only exist in the reader's checkout. CI uses the
          // commit and repository path from the link, without accessing it.
          const sourcePath = relative(pytorchSourcesDir, target).split(sep).join('/')
          if (/^[0-9a-f]{40}\/torch\//.test(sourcePath)) {
            token.attrSet('href', `https://github.com/pytorch/pytorch/blob/${sourcePath.split('/').map(encodeURIComponent).join('/')}${suffix}`)
            return renderLink(tokens, idx, options, env, renderer)
          }
          const examplePath = relative(examplesDir, target)
          if (examplePath && !isAbsolute(examplePath) && examplePath !== '..' && !examplePath.startsWith(`..${sep}`)) {
            const lab = labRoutes.get(examplePath.split(sep).join('/'))
            if (lab) {
              token.attrSet('href', lab + suffix)
              return renderLink(tokens, idx, options, env, renderer)
            }
            const downloadPath = examplePath.endsWith('.md') ? `${examplePath}.txt` : examplePath
            token.attrSet('href', `/examples/${downloadPath.split(sep).map(encodeURIComponent).join('/')}${suffix}`)
          }
        }
        // Keep VitePress's .md routing, static extensions and base handling.
        return renderLink(tokens, idx, options, env, renderer)
      }
    },
  },
  themeConfig: {
    logo: '/bookmark.svg',
    nav: [
      { text: '首页', link: '/', activeMatch: '^/(?:index(?:\\.html)?)?$' },
      { text: '课程目录', link: '/book/courses/', activeMatch: '^/book/courses/' },
      { text: '学习路线', link: '/book/', activeMatch: '^/book/(?!(courses|labs)/)' },
      { text: '实验中心', link: '/book/labs/', activeMatch: '^/book/labs/' },
      { text: '专题知识库', link: '/notes/', activeMatch: '^/notes/(?!papers/)' },
      { text: '论文', link: '/notes/papers/', activeMatch: '^/notes/papers/' },
      { text: '实践', link: '/posts/', activeMatch: '^/posts/' },
    ],
    search: {
      provider: 'local',
      options: {
        // Only the search index sees these alternate terms. Keep excerpts,
        // the reader's page and the outline free of keyword lists.
        _render: (source, env, md) => {
          const html = md.render(source, env)
          if (env.frontmatter?.search === false) return ''
          if (env.relativePath === 'book/compiler/curriculum.md') return outlineSearchHtml(html)
          const keywords = env.frontmatter?.keywords
          if (!env.relativePath.startsWith('book/courses/') || typeof keywords !== 'string') return html
          return html.replace('</h1>', () => '</h1>\n' + md.utils.escapeHtml(keywords) + '\n')
        },
        miniSearch: {
          options: { tokenize },
          searchOptions: {
            combineWith: 'AND', fuzzy: false,
            prefix: (term: string) => !/[._]/.test(term),
            boost: { title: 8, titles: 2, text: 1 },
            boostDocument: (id: string, term: string, fields: { title: string }) => {
              if (id.includes('/book/compiler/curriculum.')) return 0.6
              if (!id.includes('/book/courses/')) return 1
              return fields.title.toLowerCase().includes(term.toLowerCase()) ? 3 : 1.4
            },
          },
        },
        translations: {
          button: { buttonText: '搜索全站', buttonAriaLabel: '搜索全站' },
          modal: {
            noResultsText: '没有找到相关内容', resetButtonTitle: '清空搜索',
            displayDetails: '显示摘要', backButtonTitle: '返回',
            footer: { selectText: '打开', navigateText: '切换', closeText: '关闭' },
          },
        },
      },
    },
    sidebarMenuLabel: '课程与专题',
    returnToTopLabel: '回到顶部',
    outline: { label: '本页目录', level: [2, 3] },
    docFooter: { prev: '上一篇', next: '下一篇' },
    socialLinks: [{ icon: 'github', link: 'https://github.com/jnfkdsn/blog' }],
  },
})

// Domain landing pages show modules; a course shows its own chapter tree.
// A folder title already links to its index, so do not repeat that index as a child.
const overviewScopes = new Set(['notes', 'notes/compile', 'notes/hardware', 'notes/kernels'])
const scopes = [
  'notes', 'notes/cpp', 'notes/compile',
  'notes/compile/mlir',
  'notes/compile/tvm', 'notes/compile/pytorch-compiler',
  'notes/compile/triton', 'notes/compile/npu-ir',
  'notes/hardware', 'notes/hardware/gpu', 'notes/hardware/npu',
  'notes/kernels', 'notes/kernels/cuda', 'notes/kernels/ascend-c',
  'notes/kernels/algorithms', 'notes/inference', 'notes/inference/quantization',
  'notes/papers', 'posts', 'projects',
]

const config = withSidebar(vitePressConfig, scopes.map(scope => ({
  documentRootPath: '/docs',
  scanStartPath: scope,
  resolvePath: `/${scope}/`,
  basePath: `/${scope}/`,
  collapsed: true,
  collapseDepth: 1,
  excludeFilesByFrontmatterFieldName: 'excludeFromSidebar',
  ...(overviewScopes.has(scope) ? { excludeByFolderDepth: 2 } : {}),
  useTitleFromFileHeading: true,
  useFolderTitleFromIndexFile: true,
  useFolderLinkFromIndexFile: true,
  includeRootIndexFile: false,
  rootGroupText: readFileSync(`docs/${scope}/index.md`, 'utf8').match(/^# (.+)$/m)?.[1] ?? scope,
  rootGroupLink: 'index.md',
  rootGroupCollapsed: false,
  includeFolderIndexFile: false,
  sortMenusByFrontmatterOrder: true,
  frontmatterOrderDefaultValue: 999,
})))

// Keep book routes separate from the searchable subject collections.
// Links shared between them point to one canonical article.
const link = (text: string, path: string) => ({ text, link: path })
const course = (text: string, path: string) => link(text, '/notes/compile/' + path)
const systems = { text: '编译系统', items: [
  course('TVM', 'tvm/'), course('MLIR 专题查阅', 'mlir/'),
  course('PyTorch 与 Inductor', 'pytorch-compiler/'), course('Triton', 'triton/'),
] }
const topics = { text: '专题选读', items: [
  course('昇腾源码与案例', 'npu-ir/'), course('TVM 与 PyTorch 主题对照', 'compiler_courses_coverage'),
] }
const book = library.shelf
const article = (folder: string, name: string) => {
  const file = 'notes/compile/' + folder + '/' + name
  const source = readFileSync(resolve(docsDir, file + '.md'), 'utf8')
  const title = source.match(/^# (.+)$/m)?.[1]
  if (!title) throw new Error('文章缺少标题 ' + file)
  return link(title, '/' + (name === 'index' ? file.slice(0, -5) : file))
}
const group = (title: string, folder: string, pages: string[]) => ({
  text: title, items: pages.map(page => article(folder, page)),
})
const start = { text: '导读', items: [
  course('编译器专题', ''), course('技术全景', 'stack'), course('系统对照', 'compiler_comparison'),
  course('独立项目', 'capabilities'),
] }
Object.assign(config.themeConfig!.sidebar!, {
  ...library.sidebar,
  '/notes/compile/': [start, library.list, systems, topics, book],
  '/notes/compile/npu-ir/': [
    group('昇腾源码与案例', 'npu-ir', ['index', 'insert_slice_transfer', 'source_path', 'hfusion']), book,
  ],
})
export default config
