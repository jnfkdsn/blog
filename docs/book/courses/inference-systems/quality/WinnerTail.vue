<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const n = ref(4)
const high = ref(25)
const entries = [1,2,3,4,8,16,32,64,128]
function law(k) {
  const h = high.value / 100
  const miss = .5 ** k
  const good = (1-h) ** k - (.5-h) ** k
  return [good,Math.max(0,1-miss-good),miss]
}
const stats = computed(() => law(n.value))
const pct = x => (100*x).toFixed(2) + '%'
</script>

<template>
  <figure class="restore-fig">
    <strong>独立采样后，正确答案能否胜出</strong>
    <div class="opts">
      <button v-for="h in [25,1,0]" :key="h" :aria-pressed="high===h" @click="high=h">高分错误 {{ h }}%</button>
    </div>
    <div class="key"><span class="teal">选中正确</span><span class="gold">有正确却误选</span><span class="blue">全错</span></div>
    <div class="plot">
      <button v-for="k in entries" :key="k" class="col" :aria-pressed="n===k" :aria-label="'抽 '+k+' 次'" @click="n=k">
        <span class="bar"><i v-for="(v,i) in law(k)" :key="i" :class="['teal','gold','blue'][i]" :style="{height:100*v+'%'}" /></span>{{ k }}
      </button>
    </div>
    <div class="note" aria-live="polite">抽 {{ n }} 次，至少命中 {{ pct(1-stats[2]) }}。<br>选中正确 {{ pct(stats[0]) }}，有正确却误选 {{ pct(stats[1]) }}。</div>
    <figcaption>点柱子读数。单次正确率始终为 50%。降低高分错误的概率时，把余下的错误移到低分档。显示值四舍五入。</figcaption>
  </figure>
</template>

<style scoped>
.plot{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:3px;margin:.9rem 0}
button.col{padding:.18rem 0;min-width:0;font-size:clamp(.64rem,2.8vw,.81rem);line-height:1.8}
.bar{display:flex;height:114px;flex-flow:column-reverse;margin:1px 2px .18rem}
.bar i{background:currentColor}
.key{display:flex;flex-wrap:wrap;gap:.34rem}
.key span{border-radius:.25rem;padding:.12rem .34rem;font-size:.78rem}
</style>
