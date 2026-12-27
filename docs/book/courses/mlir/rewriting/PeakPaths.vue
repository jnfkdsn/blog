<script setup>
import { computed, ref } from 'vue'

const mode = ref(1)
const systems = ['两个终点', '统一到 S', '允许来回']
const paths = ref([['M'], ['S']])
function reset(i = mode.value) {
  mode.value = i
  paths.value = [['M'], ['S']]
}
const ends = computed(() => paths.value.map(p => p[p.length - 1]))
function next(at) {
  if (at === 'M' && mode.value !== 0) return 'S'
  if (at === 'S' && mode.value === 2) return 'M'
  return null
}
function step(i) {
  const target = next(ends.value[i])
  if (target) paths.value[i].push(target)
}
const detail = computed(() => {
  const [a, b] = ends.value
  if (a === b) return '已在 ' + a + ' 汇合。' +
    (next(a) ? '这里仍有规则可用。任选一路再走一步，两路又会分开。' : '这里已经没有规则可用，两路都到达了正规形。')
  if (mode.value === 0) return 'M 和 S 都是正规形，两个不同的终点无法再汇合。'
  if (mode.value === 1) return '让左路再走一步。右路可以留在 S。'
  return '两路现在不同。只推进一路，就能在另一路所在的点汇合。'
})
</script>

<template>
  <div class="bench">
    <div class="bar"><button v-for="(s,i) of systems" :key="s" :aria-pressed="mode===i" @click="reset(i)">{{ s }}</button></div>
    <div class="mono">A → M　 A → S <span v-if="mode">　M → S</span><span v-if="mode===2">　 S → M</span></div>
    <div class="flow">
      <div v-for="(p,i) of paths" :key="i">
        <strong>{{ i?'右':'左' }}路</strong>　首步之后又走了 {{ p.length-1 }} 步
        <div class="trail mono">A → {{ p.length > 5 ? '… → ' : '' }}{{ p.slice(-5).join(' → ') }}</div>
        <button type="button" :disabled="!next(ends[i])" @click="step(i)">
          {{ i?'右':'左' }}路{{ next(ends[i]) ? '走到 '+next(ends[i]) : '已停在 '+ends[i] }}
        </button>
      </div>
    </div>
    <div class="result" role="status">{{ detail }}</div>
    <button type="button" @click="reset()">回到首步分叉</button>
  </div>
</template>

<style scoped>
@import './workbench.css';
.bench .trail { margin: .5rem 0; font-size: 1rem; color: var(--tone) }
.bench .flow { align-items: stretch }
.bench button:disabled { color: var(--vp-c-text-2); border-color: transparent; cursor: default }
.bench .result { margin-bottom: .7rem }
</style>
