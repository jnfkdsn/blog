import { onMounted, onUnmounted, watch, type Ref } from 'vue'
import { useData } from 'vitepress'

export interface Place {
  course: string
  lesson: string
  title: string
  section?: string
  via?: string
}

export function placeKey(base: string) {
  return base + 'last-lesson'
}

// One bookmark on this device. Never persist free-form query strings or search input.
export function useReadingPlace(active: Ref<{ key: string } | undefined>) {
  const { frontmatter, page, site } = useData()
  let stop: (() => void) | undefined
  onMounted(() => {
    stop = watch([() => frontmatter.value.article, () => active.value?.key], ([article, via], _, cleanup) => {
      if (!article) return
      const place: Place = {
        course: frontmatter.value.course.link,
        lesson: article.link,
        title: page.value.title,
        via,
      }
      const headings = Array.from(document.querySelectorAll<HTMLElement>('.vp-doc :is(h2,h3)[id]'))
      let lastSection: string | undefined
      let frame = 0
      function save() {
        frame = 0
        let section = ''
        for (const heading of headings) {
          if (heading.getBoundingClientRect().top > 150) break
          section = heading.id
        }
        if (lastSection === section) return
        lastSection = section
        try {
          localStorage.setItem(placeKey(site.value.base), JSON.stringify({ ...place, section }))
        } catch { /* Storage can be disabled. Reading and navigation stay available. */ }
      }
      function schedule() {
        if (!frame) frame = requestAnimationFrame(save)
      }
      // Scroll just the sidebar, without disturbing an incoming section link.
      frame = requestAnimationFrame(() => {
        const sidebar = document.querySelector<HTMLElement>('.VPSidebar')
        const row = sidebar?.querySelector('.is-active > .item')
        if (sidebar && row) {
          const { top, bottom } = row.getBoundingClientRect()
          if (top < 72 || bottom > sidebar.clientHeight - 24) {
            sidebar.scrollTop += top - sidebar.clientHeight * .4
          }
        }
        save()
      })
      window.addEventListener('scroll', schedule, { passive: true })
      cleanup(() => {
        cancelAnimationFrame(frame)
        window.removeEventListener('scroll', schedule)
      })
    }, { immediate: true, flush: 'post' })
  })
  onUnmounted(() => stop?.())
}
