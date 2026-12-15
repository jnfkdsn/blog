import { h, ref } from 'vue'
import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import ReadingPath from './ReadingPath.vue'
import './library.css'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout: () => h(DefaultTheme.Layout, null, {
    'doc-before': () => h(ReadingPath),
    'doc-footer-before': () => h(ReadingPath, { footer: true }),
  }),
  enhanceApp({ app, router }) {
    const via = ref('')
    app.provide('book-route', via)
    if (typeof window !== 'undefined') {
      // A query can change without changing the Markdown file (also on Back).
      router.onAfterRouteChange = () => {
        via.value = new URLSearchParams(location.search).get('via') ?? ''
      }
    }
  },
} satisfies Theme
