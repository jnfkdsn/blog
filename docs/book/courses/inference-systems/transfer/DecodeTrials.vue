<script setup>
import { computed, ref } from 'vue'
import '../recovery/trace.css'
const mode = ref(1)
const round = ref(0)
const data = [
  [[27.249664306640625,24.757183074951172,23.87763214111328,27.866783142089844,29.40006446838379],
   [5.818079948425293,15.29644775390625,10.118144035339355,8.87059211730957,8.835071563720703]],
  [[26.653696060180664,33.74991989135742,21.725183486938477,24.739839553833008,26.34547233581543],
   [5.971936225891113,13.642399787902832,10.231807708740234,8.893440246582031,8.91596794128418]]
]
const row = computed(()=>data[round.value][mode.value])
const labels = ['短批','预报长批','实测长批','等长','等长拆组','混长']
const bars = computed(()=>[row.value[0],row.value[0]*1970/770,...row.value.slice(1)])
const diff = computed(()=>row.value[3]-row.value[2])
</script>

<template>
  <figure class="restore-fig">
    <strong>同一设备上的单步时间 · 毫秒</strong>
    <div class="opts"><button v-for="(s,i) in ['逐个提交','图重放']" :key="s" :aria-pressed="i===mode" @click="mode=i">{{ s }}</button></div>
    <div class="opts"><button v-for="(s,i) in ['第一轮','第二轮']" :key="s" :aria-pressed="i===round" @click="round=i">{{ s }}</button></div>
    <div class="bar" v-for="(v,i) in bars" :key="i">
      <span>{{ labels[i] }}</span><div><i :style="{width:v/Math.max(...bars)*100+'%',background:i===1?'var(--sand)':i<3?'var(--sea)':'var(--blue)'}"></i></div>
      <span>{{ v.toFixed(2) }}</span>
    </div>
    <div class="note" aria-live="polite">实测长短比 {{ (row[1]/row[0]).toFixed(2) }}。等长拆组后{{ diff>0?'多用':'少用' }} {{ Math.abs(diff).toFixed(2) }} ms。</div>
    <figcaption>预报由本轮短批乘以 1970/770 得到。下三条的总历史相同。每次切换按当前最大值定标，计算使用原始中位数，只在显示时取两位小数。</figcaption>
  </figure>
</template>
<style scoped>
.bar {display:grid;grid-template-columns:4.4em 1fr 3.2em;gap:.4em;align-items:center;margin:.45em 0}
.bar>div {background:var(--vp-c-divider);border-radius:4px}
.bar i {display:block;height:.87em;border-radius:4px}
.bar span:last-child {text-align:right}
</style>
