import { readFileSync } from 'node:fs'
import { dirname, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { labPages } from '../scripts/lab-pages.mjs'

const examples = fileURLToPath(new URL('../examples/', import.meta.url))
const routeDir = fileURLToPath(new URL('./book/labs/', import.meta.url))

// Keep the original URLs. Resolve local links from the handbook, not the virtual page.
export default {
  paths() {
    return labPages.map(({ slug, source }) => {
      const path = resolve(examples, source)
      const imports = new Set()
      let content = readFileSync(path, 'utf8')
        .replace(/^<a id="([^"]+)"><\/a>\n\n(#{2,5} .+)$/gm, '$2 {#$1}')
        .replace(/\]\((\.\.?\/[^)#?]+)([^)]*)\)/g, (_, href, suffix) => {
          const target = resolve(dirname(path), href)
          const link = relative(routeDir, target).replaceAll('\\', '/')
          return '](' + link + suffix + ')'
        })
        .replace(/^\[下载[^\]\n]*\]\(https:\/\/jnfkdsn\.github\.io\/blog\/examples\/labs\/([\w-]+)\.zip\)$/gm, (_, name) => {
          imports.add("import LabEntry from '../../.vitepress/theme/LabEntry.vue'")
          return '<LabEntry name="' + name + '" />'
        })
        .replace(/^<!-- figure: (\w+) -->$/gm, (_, component) => {
          imports.add("import " + component + " from '../../.vitepress/theme/labs/" + component + ".vue'")
          return '<' + component + ' />'
        })
      if (imports.size) content += '\n<script setup>\n' + [...imports].join('\n') + '\n</script>\n'
      content = content.replaceAll('](https://jnfkdsn.github.io/blog/', '](/')
      return { params: { lab: 'book/labs/' + slug }, content }
    })
  },
}
