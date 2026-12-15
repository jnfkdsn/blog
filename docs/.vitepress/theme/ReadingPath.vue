<script setup lang="ts">
import { computed, inject, onMounted, ref } from 'vue'
import { useData, withBase } from 'vitepress'
import BookIcon from './BookIcon.vue'
import ResumeLink from './ResumeLink.vue'
import { useReadingPlace } from './readingPlace'

const props = defineProps<{ footer?: boolean }>()
const { frontmatter } = useData()
const via = inject('book-route', ref(''))
const ready = ref(false)
onMounted(() => { ready.value = true })
const active = computed(() => ready.value && frontmatter.value.routes?.find(
  (route: { key: string }) => route.key === via.value))
const position = computed(() => {
  const { part, chapter } = frontmatter.value
  if (!chapter) return part
  const [number, article] = part.split(' · ')
  return number + '　' + chapter + ' · 第 ' + article + ' 篇'
})
if (!props.footer) useReadingPlace(active)
</script>

<template>
  <template v-if="!footer && frontmatter.summary">
    <nav class="book-location course-entry" aria-label="课程入口">
      <a :href="withBase('/book/courses/')"><BookIcon name="book"/>课程目录</a>
      <span>{{ frontmatter.summary.scope }} · {{ frontmatter.summary.articles }} 篇</span>
      <a class="more-link" :href="withBase(frontmatter.summary.first.link)">开始阅读<BookIcon name="arrow" /></a>
    </nav>
    <ResumeLink :key="frontmatter.summary.link" :course="frontmatter.summary.link" />
  </template>
  <nav v-if="frontmatter.course && !footer" class="book-location" aria-label="所在课程">
    <a :href="withBase(frontmatter.course.link)"><BookIcon name="book"/>{{ frontmatter.course.text }}</a>
    <span>{{ position }}</span>
    <template v-if="active">
      <a :href="withBase(active.route.link)">{{ active.program }} 选读 {{ active.position }} / {{ active.total }}</a>
    </template>
  </nav>
  <template v-if="frontmatter.course && footer">
    <nav v-if="active" class="book-continue" aria-label="沿路线继续">
      <a :href="withBase(active.route.link)">{{ active.route.text }}</a>
      <a class="route-next" :href="withBase(active.next.link)">{{ active.next.text }} →</a>
    </nav>
    <nav v-else-if="frontmatter.routes?.length && !frontmatter.next" class="book-choices" aria-label="其他读法">
      <span>沿同一份实验继续</span>
      <a v-for="branch in frontmatter.routes" :key="branch.key" class="route-choice"
         :href="withBase(branch.next.link)">{{ branch.program }} · {{ branch.route.text }}</a>
    </nav>
    <div v-if="active || !frontmatter.next" class="book-stop">
      <span v-if="!frontmatter.next">本课当前可读内容到此结束</span>
      <span v-else>按课程顺序阅读</span>
      <a :href="withBase(frontmatter.course.link)">本课目录</a>
    </div>
  </template>
</template>
