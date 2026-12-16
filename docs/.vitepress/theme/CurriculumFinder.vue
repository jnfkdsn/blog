<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { useData, withBase } from 'vitepress'
import BookIcon from './BookIcon.vue'
import { filterDirectory } from './directory.mjs'

const { frontmatter } = useData()
const query = ref('')
const limit = ref(6)
const box = ref<HTMLElement>()
const input = ref<HTMLInputElement>()
const examples = ['SSA 构造', 'Andersen', 'IRMapping', 'cp.async', '贝叶斯优化']
type Entry = { id: string, title: string, trail: string, status: string, keys: string[], text: string }
const entries = shallowRef<Entry[]>([])
const normalize = (text: string) => text.normalize('NFKC').toLowerCase().replace(/\s+/g, '')

function indexOutline(root: Element) {
  const index: Entry[] = []
  const keys = (node: HTMLElement) => (node.dataset.keys || '').split('、').map(normalize).filter(Boolean)
  for (const course of root.querySelectorAll<HTMLDetailsElement>('.outline-course')) {
    const head = course.querySelector('summary')!
    const name = head.firstChild!.textContent!.trim()
    const count = head.querySelector('small')!.textContent!.replace('· ', '')
    index.push({ id: course.id, title: name, trail: '整门课程', status: count, keys: keys(course), text: '' })
    let topic = ''
    for (const child of course.children) {
      if (child.classList.contains('outline-topic')) topic = child.querySelector('span')!.textContent!
      if (!(child instanceof HTMLDetailsElement)) continue
      const number = child.querySelector('summary span')!.textContent
      const title = child.querySelector('summary strong')!.textContent!
      const status = child.querySelector('summary small')!.textContent!
      const trail = [name, topic, '第 ' + number + ' 章'].filter(Boolean).join(' · ')
      const text = Array.from(child.querySelectorAll('.chapter-points'), p => p.textContent).join(' ')
      index.push({ id: child.id, title, trail, status, keys: keys(child), text: normalize(text) })
    }
  }
  return index
}

const hits = computed(() => {
  const key = normalize(query.value)
  if (!key) return []
  const words = query.value.trim().split(/\s+/).map(normalize)
  return entries.value.map(entry => {
    const title = normalize(entry.title)
    let score = 0
    if (title === key || entry.keys.includes(key)) score = 6
    else if (title.includes(key)) score = 5
    else if (entry.keys.some(k => k.includes(key))) score = 4
    else if (entry.text.includes(key)) score = 3
    else if (words.every(w => [title, entry.text, normalize(entry.trail), ...entry.keys].some(s => s.includes(w)))) score = 1
    return { ...entry, score }
  }).filter(item => item.score).sort((a, b) => b.score - a.score)
})
const courses = computed(() => {
  const slugs = new Set(entries.value.map(e => e.id))
  return frontmatter.value.catalog.filter(c => slugs.has('course-' + c.slug))
})
const readings = computed(() => {
  if (!normalize(query.value)) return []
  return filterDirectory(courses.value, query.value)
    .flatMap(([, courses]) => courses.flatMap(course => course.matches.map(article => ({
      title: article.sections[0]?.text || article.text,
      course: article.sections.length ? article.text : course.text,
      link: article.link + (article.sections.length ? '#' + article.sections[0].id : ''),
    })))).slice(0, 3)
})

watch(query, () => { limit.value = 6 })
function reveal(id: string, focus = false) {
  const target = document.getElementById(id)
  const course = target?.closest<HTMLDetailsElement>('.outline-course')
  if (!target || !course) return
  course.open = true
  if (target instanceof HTMLDetailsElement) target.open = true
  if (focus) target.querySelector('summary')?.focus({ preventScroll: true })
  target.scrollIntoView({ block: 'start' })
}
function fromHash() {
  if (/^#(?:course|chapter|topic)-/.test(location.hash)) reveal(location.hash.slice(1))
}
function visit(event: MouseEvent, id: string) {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
  // Native same-page links preserve Back and copyable URLs. Open both levels
  // before the browser or the VitePress router calculates the scroll position.
  reveal(id, true)
}
onMounted(() => {
  entries.value = indexOutline(box.value!.closest('.vp-doc')!)
  fromHash()
  window.addEventListener('hashchange', fromHash)
  window.addEventListener('popstate', fromHash)
})
onUnmounted(() => {
  window.removeEventListener('hashchange', fromHash)
  window.removeEventListener('popstate', fromHash)
})
</script>

<template>
  <section ref="box" id="find-chapter" class="outline-finder" role="search" aria-label="查全书目录">
    <label>
      <BookIcon name="search" />
      <input ref="input" v-model="query" type="search" placeholder="查课程、章名或知识点" aria-label="查课程、章名或知识点" />
    </label>
    <div v-if="!query.trim()" class="outline-suggestions">
      <button v-for="word in examples" :key="word" type="button" @click="query = word">{{ word }}</button>
    </div>
    <template v-else>
      <div class="outline-count">
        <span role="status">{{ hits.length }} 项目录匹配</span>
        <button type="button" @click="query = ''; input?.focus()">清空</button>
      </div>
      <div v-if="readings.length" class="outline-readings">
        <b>直接阅读</b>
        <a v-for="r in readings" :key="r.link" :href="withBase(r.link)">
          {{ r.title }} <small>{{ r.course }}</small>
        </a>
      </div>
      <a v-for="hit in hits.slice(0, limit)" :key="hit.id" class="outline-hit"
         :href="'#' + hit.id" @click="visit($event, hit.id)">
        <small>{{ hit.trail }}</small>
        <span>{{ hit.title }}</span><em>{{ hit.status }}</em>
      </a>
      <button v-if="hits.length > limit" type="button" @click="limit += 10">再看 {{ Math.min(10, hits.length - limit) }} 项</button>
      <p v-if="!hits.length && !readings.length">未找到相关课程或章节。可以换个词，或用顶部搜索查找正文。</p>
    </template>
  </section>
</template>

<style>
.compiler-outline .vp-doc .outline-finder {
  border-radius: 14px;
  background: var(--vp-c-bg-soft);
  padding: 16px;
  margin: 20px 0;
  scroll-margin-top: 100px;
}
.outline-finder label { display:flex; align-items:center; gap:10px; border-radius:9px; padding:0 12px; color:var(--vp-c-text-2); background:var(--vp-c-bg); border:1px solid var(--vp-c-divider); }
.outline-finder label:focus-within { border-color:var(--vp-c-brand-1); }
.outline-finder input { width:100%; min-width:0; height:44px; color:var(--vp-c-text-1); font-size:16px; }
.outline-suggestions, .outline-count { display:flex; flex-wrap:wrap; gap:4px 12px; margin:10px 0 0; align-items:center; }
.outline-count { color:var(--vp-c-text-2); font-size:14px; justify-content:space-between; }
.outline-finder button { color:var(--vp-c-brand-1); font-size:14px; padding:4px 0; }
.outline-finder button:hover { text-decoration:underline; }
.outline-finder .outline-readings { display:grid; gap:5px; padding:10px 0; font-size:14px; }
.outline-finder small { color:var(--vp-c-text-2); font-size:13px; }
.compiler-outline .vp-doc a.outline-hit {
  display:grid; grid-template-columns:1fr auto; gap:2px 10px; align-items:center;
  border-top:1px solid var(--vp-c-divider); padding:12px 0; font-size:16px;
  text-decoration:none; line-height:1.6; overflow-wrap:anywhere;
}
.outline-hit small { grid-column:1 / -1; }
.outline-hit em { font-style:normal; color:var(--vp-c-text-2); font-size:13px; }
.outline-hit:hover span { text-decoration:underline; }
.compiler-outline .vp-doc .outline-course { scroll-margin-top:100px; }
.compiler-outline .vp-doc .outline-course[open] { padding-bottom:12px; }
.compiler-outline .vp-doc .outline-course summary { margin:0; }
.compiler-outline .vp-doc .outline-course > summary { padding-block:12px; }
.compiler-outline .vp-doc .outline-course p { font-size:15px; margin:0 0 12px; }
.compiler-outline .vp-doc .topic-jumps { display:flex; flex-wrap:wrap; gap:4px 18px; }
.compiler-outline .vp-doc .topic-jumps a { font-size:14px; line-height:1.85; }
.compiler-outline .vp-doc p.outline-topic {
  font-weight:650; margin:22px 0 6px; color:var(--vp-c-text-1);
  padding-left:10px; border-left:3px solid var(--vp-c-brand-2); line-height:1.5;
  scroll-margin-top:108px; display:flex; align-items:baseline; justify-content:space-between; gap:6px;
}
.compiler-outline .vp-doc .outline-topic a { font-weight:400; font-size:12px; white-space:nowrap; }
.compiler-outline .vp-doc details.outline-chapter {
  margin:0; padding:0; border:0; border-bottom:1px solid var(--vp-c-divider);
  border-radius:0; scroll-margin-top:110px;
}
.compiler-outline .vp-doc .outline-chapter summary {
  display:grid; grid-template-columns:2ch 1fr auto 14px; align-items:baseline; gap:10px;
  font-size:15px; color:var(--vp-c-text-1); padding:10px 2px; overflow-wrap:anywhere;
}
.outline-chapter summary::-webkit-details-marker { display:none; }
.compiler-outline .vp-doc .outline-course .outline-chapter summary strong { font-weight:500; color:var(--vp-c-text-1); }
.outline-chapter summary span, .outline-chapter summary small { font-size:13px; color:var(--vp-c-text-2); font-weight:400; }
.outline-chapter summary span { font-variant-numeric:tabular-nums; }
.outline-chapter summary::after { content:'+'; font-weight:400; color:var(--vp-c-text-2); }
.outline-chapter[open] summary::after { content:'−'; }
.compiler-outline .vp-doc .outline-course .outline-chapter[open] summary strong,
.compiler-outline .vp-doc .outline-course .outline-chapter summary:hover strong { color:var(--vp-c-brand-1); }
.compiler-outline .vp-doc .outline-chapter:target { background:var(--vp-c-brand-soft); border-radius:8px; padding:0 10px; }
.compiler-outline .vp-doc .outline-chapter p.chapter-points { line-height:1.8; font-size:14px; color:var(--vp-c-text-2); overflow-wrap:anywhere; }
.compiler-outline .vp-doc .outline-chapter p, .compiler-outline .vp-doc .outline-chapter ul { margin:0 0 12px; }
.compiler-outline .vp-doc .outline-chapter li { font-size:15px; line-height:1.65; }
@media (max-width: 540px) {
  .compiler-outline .vp-doc details.outline-course { padding-inline:11px; }
  .compiler-outline .vp-doc .outline-chapter summary { gap:6px; }
  .compiler-outline .vp-doc .outline-finder { padding:12px; }
}
</style>
