<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData, withBase } from 'vitepress'
import BookIcon from './BookIcon.vue'
import ResumeLink from './ResumeLink.vue'

interface Course {
  slug: string
  area: string
  text: string
  description: string
  scope: string
  articles: number
  link: string
  lessons: { text: string; link: string }[]
}
const { frontmatter } = useData()
const query = ref('')
const normalize = (text: string) => text.toLowerCase().replace(/\s+/g, '')
const results = computed(() => {
  const groups = new Map<string, (Course & { matches: Course['lessons'] })[]>()
  const key = normalize(query.value)
  for (const course of frontmatter.value.catalog as Course[]) {
    const matches = key ? course.lessons.filter(lesson => normalize(lesson.text).includes(key)) : []
    if (!matches.length && ![course.text, course.area, course.description].some(s => normalize(s).includes(key))) continue
    if (!groups.has(course.area)) groups.set(course.area, [])
    groups.get(course.area)!.push({ ...course, matches })
  }
  return Array.from(groups)
})
const icons = {
  'programming-languages': 'code',
  'traditional-compiler': 'network',
  'mlir': 'layers',
  'workloads': 'tiles',
  'compilation-principles': 'chip',
} as const
</script>

<template>
  <section class="directory">
    <div class="directory-head">
      <div>
        <p class="kicker">COURSES</p>
        <h1>课程目录</h1>
      </div>
      <label class="lesson-filter">
        <BookIcon name="search" />
        <input v-model="query" type="search" placeholder="筛选课程或文章" aria-label="筛选课程或文章" />
      </label>
    </div>
    <p class="library-lead">这里列出已经可以阅读的篇目。章号沿用各课完整大纲，同一章可以分成多篇。</p>
    <ResumeLink />
    <div aria-live="polite">
      <p v-if="!results.length" class="empty-result">
        没有匹配的课程或文章。可以换个关键词，或用顶部搜索查找正文。
        <button type="button" @click="query = ''">查看全部课程</button>
      </p>
      <section v-for="[area, courses] in results" :id="area" :key="area" class="directory-group">
        <h2>{{ area }}</h2>
        <div class="directory-list">
          <article v-for="course in courses" :key="course.slug">
            <a :href="withBase(course.link)" class="directory-row">
              <span class="subject-icon" :class="course.slug">
                <BookIcon :name="icons[course.slug as keyof typeof icons] ?? 'book'" />
              </span>
              <div class="subject-title">
                <h3>{{ course.text }}</h3>
                <p>{{ course.description }}</p>
              </div>
              <span class="subject-count">{{ course.scope }} · {{ course.articles }} 篇</span>
              <BookIcon name="arrow" />
            </a>
            <ul v-if="course.matches.length" class="lesson-matches">
              <li v-for="lesson in course.matches" :key="lesson.link">
                <a :href="withBase(lesson.link)">{{ lesson.text }}</a>
              </li>
            </ul>
          </article>
        </div>
      </section>
    </div>
  </section>
</template>

<style>
.directory-head, .lesson-filter { display: flex; align-items: center; }
.directory-head { justify-content: space-between; align-items: flex-end; gap: 16px; }
.lesson-filter {
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  border-radius: 9px;
  padding: 10px 14px;
  gap: 10px;
  color: var(--muted-ink);
  font-size: 15px;
}
.lesson-filter:focus-within { border-color: var(--vp-c-brand-1); box-shadow: 0 0 0 3px var(--vp-c-brand-soft); }
.lesson-filter input { width: 228px; color: var(--vp-c-text-1); outline: none; }
.lesson-filter input::placeholder { color: var(--muted-ink); }
.directory-group { margin-top: 36px; scroll-margin-top: 90px; }
.directory-group h2 { font-size: 22px; margin-bottom: 14px; }
.directory-list {
  border-radius: 13px;
  background-color: var(--vp-c-bg);
  border: 1px solid var(--vp-c-divider);
  padding-inline: 22px;
}
.directory-list article + article { border-top: 1px solid var(--vp-c-divider); }
.directory-row {
  padding: 20px 0;
  display: grid;
  grid-template-columns: auto 1fr auto auto;
  gap: 18px;
  align-items: center;
}
.subject-icon {
  display:grid;
  place-items:center;
  width: 50px;
  height: 50px;
  border-radius: 12px;
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
}
.subject-icon svg { width: 25px; height: 25px; }
.subject-icon.mlir, .subject-icon.programming-languages {
  color: #3559a0;
  background: #e5efff;
}
.subject-icon.workloads { color: #a45823; background: #fdf0db; }
.dark .subject-icon { background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); }
.subject-title h3 { font-size:19px; line-height:1.55; font-weight: 700; }
.directory-row:hover h3, .directory-row:hover > svg { color: var(--vp-c-brand-1); }
.subject-title p { font-size:15px; color: var(--vp-c-text-2); line-height:1.75; margin-top: 3px; }
.subject-count { font-size: 14px; color: var(--muted-ink); }
.lesson-matches { margin: -3px 0 15px 68px; }
.lesson-matches a, .empty-result button { color: var(--vp-c-brand-1); font-size: 15px; display:block; padding-block: 5px; }
.lesson-matches a:hover, .empty-result button:hover { text-decoration: underline; }
.empty-result { padding-block: 38px; }
@media(max-width: 959px) {
  .directory-row { grid-template-columns: auto 1fr auto; gap: 6px 15px; }
  .directory-row > svg { grid-area: 1 / 3; }
  .subject-icon { align-self: start; }
  .subject-count { grid-column: 2; }
}
@media(max-width: 759px) {
  .directory-head { display: block; }
  .directory-head .lesson-filter { margin-top: 22px; }
  .lesson-filter input { width: 100%; min-width:0; }
  .directory-group { margin-top: 26px; }
  .directory-group h2 { font-size: 19px; }
  .directory-list { padding-inline: 16px; }
  .directory-row { grid-template-columns:auto 1fr; padding-block:17px; gap: 9px 10px; }
  .directory-row > svg { display: none; }
  .subject-icon { width: 33px; height:33px; border-radius: 8px; }
  .subject-icon svg { height: 19px; width: 19px; }
  .subject-title { display: contents; }
  .subject-title h3 { font-size: 17px; }
  .subject-title p, .subject-count { grid-column: 1 / -1; margin: 0; }
  .subject-count { font-size:13px; }
  .lesson-matches { margin-left: 0; }
}
</style>
