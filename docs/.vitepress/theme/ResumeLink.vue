<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useData, withBase, type DefaultTheme } from 'vitepress'
import BookIcon from './BookIcon.vue'
import { placeKey, type Place } from './readingPlace'

const props = defineProps<{ course?: string }>()
const { site, theme } = useData()
const saved = ref<Place>()
const key = placeKey(site.value.base)
function read() {
  try {
    saved.value = JSON.parse(localStorage.getItem(key) ?? 'null')
  } catch { saved.value = undefined }
}
function clear() {
  saved.value = undefined
  try { localStorage.removeItem(key) } catch { /* Private browsing */ }
}
function lessonTitle(items: DefaultTheme.SidebarItem[], link: string): string | undefined {
  for (const item of items) {
    if (item.link === link) return item.text?.split('　').at(-1)
    const title = item.items && lessonTitle(item.items, link)
    if (title) return title
  }
}
const resume = computed(() => {
  const p = saved.value
  if (!p || (props.course && p.course !== props.course)) return
  if (!/^\/book\/courses\/[\w-]+\/$/.test(p.course) || typeof p.lesson !== 'string' || !p.lesson.startsWith(p.course)) return
  // Don't offer a broken bookmark after a course has been reorganised.
  const groups = theme.value.sidebar?.[p.course]
  const title = Array.isArray(groups) && lessonTitle(groups, p.lesson)
  if (!title) return
  const query = p.via && /^[\w-]+\/[\w-]+$/.test(p.via) ? '?via=' + p.via : ''
  const hash = p.section ? '#' + encodeURIComponent(p.section) : ''
  return { title, link: withBase(p.lesson + query + hash), course: groups[0].items[0].text }
})
onMounted(() => {
  read()
  window.addEventListener('storage', read)
})
onUnmounted(() => window.removeEventListener('storage', read))
</script>

<template>
  <div v-if="resume" class="resume-bar">
    <a :href="resume.link">
      <span><BookIcon name="save" />继续阅读</span>
      <strong>{{ course ? '' : resume.course + ' · ' }}{{ resume.title }}</strong>
      <BookIcon name="arrow" />
    </a>
    <button type="button" title="清除本机续读记录" aria-label="清除本机续读记录" @click="clear">
      <BookIcon name="close" />
    </button>
  </div>
</template>

<style>
.resume-bar, .resume-bar a, .resume-bar span, .resume-bar button { display:flex; align-items:center; }
.resume-bar { margin-top: 24px; padding: 7px 10px 7px 19px; background: var(--vp-c-brand-soft); border-radius: 10px; }
.resume-bar a { gap: 14px; flex: 1; font-size: 15px; line-height: 1.6; padding-block: 7px; }
.resume-bar span { color: var(--vp-c-brand-1); gap: 7px; font-weight: 650; flex-shrink:0; }
.resume-bar span svg { width: 17px; }
.resume-bar a strong { font-weight: 500; }
.resume-bar a:hover strong { text-decoration: underline; text-underline-offset: 4px; }
.resume-bar button { flex-shrink: 0; padding: 10px; color: var(--vp-c-text-2); }
.resume-bar button:hover, .resume-bar a > svg { color: var(--vp-c-brand-1); }
.course-contents .resume-bar { margin: -2px 0 22px; }
@media (max-width: 640px) {
  .resume-bar a { display: block; font-size: 14px; }
  .resume-bar span { margin-bottom: 4px; }
  .resume-bar a > svg { display:none; }
}
</style>
