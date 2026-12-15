<script setup lang="ts">
import { computed, inject, onMounted, ref } from 'vue'
import { useData, withBase } from 'vitepress'

defineProps<{ footer?: boolean }>()
const { frontmatter } = useData()
const via = inject('book-route', ref(''))
const ready = ref(false)
onMounted(() => { ready.value = true })
const active = computed(() => ready.value && frontmatter.value.routes?.find(
  (route: { key: string }) => route.key === via.value))
</script>

<template>
  <nav v-if="frontmatter.course && !footer" class="book-location" aria-label="所在课程">
    <a :href="withBase(frontmatter.course.link)">{{ frontmatter.course.text }}</a>
    <template v-if="active">
      <span>·</span>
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
