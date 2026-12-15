import { readFileSync } from 'node:fs'
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitepress'
import { withSidebar } from 'vitepress-sidebar'

import { readBook } from '../../scripts/book.mjs'

// Keep course source downloads as static files in links and the client router.
process.env.VITE_EXTRA_EXTENSIONS = [process.env.VITE_EXTRA_EXTENSIONS, 'py', 'c', 'cpp', 'toy', 'll', 'mlir', 'cu', 'ttir', 'ttgir', 'llir', 'ptx', 'csv'].filter(Boolean).join(',')

const examplesDir = fileURLToPath(new URL('../../examples/', import.meta.url))
const pytorchSourcesDir = fileURLToPath(new URL('../../.sources/pytorch/', import.meta.url))

const library = readBook(fileURLToPath(new URL('../', import.meta.url)))

const vitePressConfig = defineConfig({
  base: '/blog/',
  title: '学习记录',
  description: 'AI 编译器、算子优化与推理系统知识库',
  lang: 'zh-CN',
  transformPageData({ relativePath, frontmatter }) {
    if (relativePath.startsWith('book/')) {
      const lesson = library.pages.get(relativePath)
      frontmatter.prev = lesson?.prev ?? false
      frontmatter.next = lesson?.next ?? false
      if (lesson && !lesson.course) {
        frontmatter.pageClass = [frontmatter.pageClass, 'course-contents'].filter(Boolean).join(' ')
      }
      if (lesson?.course) {
        frontmatter.course = lesson.course
        frontmatter.routes = lesson.routes
      }
      return
    }
  },
  markdown: {
    math: true,
    config(md) {
      const renderLink = md.renderer.rules.link_open!
      md.renderer.rules.link_open = (tokens, idx, options, env, renderer) => {
        const token = tokens[idx]
        const href = token.attrGet('href')
        // Markdown links open the source in editors; VitePress serves the
        // selected copies created by scripts/publish-examples.mjs.
        if (env.path && href && /^\.\.?\//.test(href)) {
          const [, path, suffix = ''] = href.match(/^([^?#]*)([?#].*)?$/)!
          const target = resolve(dirname(env.path), decodeURIComponent(path))
          // The source need only exist in the reader's checkout. CI uses the
          // commit and repository path from the link, without accessing it.
          const sourcePath = relative(pytorchSourcesDir, target).split(sep).join('/')
          if (/^[0-9a-f]{40}\/torch\//.test(sourcePath)) {
            token.attrSet('href', `https://github.com/pytorch/pytorch/blob/${sourcePath.split('/').map(encodeURIComponent).join('/')}${suffix}`)
            return renderLink(tokens, idx, options, env, renderer)
          }
          const examplePath = relative(examplesDir, target)
          if (examplePath && !isAbsolute(examplePath) && examplePath !== '..' && !examplePath.startsWith(`..${sep}`)) {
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
    nav: [
      { text: '首页', link: '/' },
      { text: '教材', link: '/book/' },
      { text: '知识库', link: '/notes/' },
      { text: '编程基础', link: '/notes/cpp/' },
      { text: '编译器', link: '/notes/compile/' },
      { text: '算子优化', link: '/notes/kernels/' },
      { text: '推理系统', link: '/notes/inference/' },
      { text: '实践', items: [
        { text: '实践记录', link: '/posts/' },
        { text: '项目实战', link: '/projects/' },
      ] },
    ],
    search: {
      provider: 'local',
      options: { translations: { button: { buttonText: '搜索', buttonAriaLabel: '搜索本站' } } },
    },
    sidebarMenuLabel: '课程与专题',
    returnToTopLabel: '回到顶部',
    outline: { label: '目录', level: [2, 3] },
    docFooter: { prev: '上一篇', next: '下一篇' },
    socialLinks: [{ icon: 'github', link: 'https://github.com/jnfkdsn' }],
  },
})

// Domain landing pages show modules; a course shows its own chapter tree.
// A folder title already links to its index, so do not repeat that index as a child.
const overviewScopes = new Set(['notes', 'notes/compile', 'notes/kernels'])
const scopes = [
  'notes', 'notes/cpp', 'notes/compile',
  'notes/compile/traditional', 'notes/compile/ai-basics', 'notes/compile/mlir',
  'notes/compile/tvm', 'notes/compile/pytorch-compiler',
  'notes/compile/triton', 'notes/compile/npu-ir',
  'notes/kernels', 'notes/kernels/cuda', 'notes/kernels/ascend-c',
  'notes/kernels/algorithms', 'notes/inference', 'notes/inference/quantization',
  'posts', 'projects',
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

Object.assign(config.themeConfig!.sidebar!, library.sidebar)
export default config
