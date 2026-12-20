<script setup>
import { ref, computed } from 'vue'
import './figures.css'
const z = ref(-1), local = ref(true), k = ref(2)
const v = [2, -1.5, 1]
const result = computed(() => {
  const score = [1, 0, z.value]
  const rank = [0,1,2].sort((i,j) => score[j]-score[i])
  const live = rank.slice(0,k.value)
  const tie = score[rank[k.value-1]] === score[rank[k.value]]
  const mass = score.map((x,i) => (live.includes(i)||!local.value) ? Math.exp(x) : 0)
  const sum = mass.reduce((a,b) => a+b)
  const rows = score.map((x,i) => ({z:x, active:live.includes(i), w:live.includes(i)?mass[i]/sum:0}))
  const out = rows.reduce((s,row,i) => s+row.w*v[i],0)
  return {out, tie, rows:rows.map((row,i) => ({...row, grad:v[i]*row.w-out*mass[i]/sum}))}
})
</script>
<template>
  <figure class="exp-figure">
    <strong>同一组专家，两个归一化范围</strong>
    <div class="controls">
      <button v-for="n in [1,2]" :key="n" :aria-pressed="k===n" @click="k=n">Top-{{ n }}</button>
      <button :aria-pressed="local" @click="local=true">仅在入选者中</button>
      <button :aria-pressed="!local" @click="local=false">保留全体分母</button>
    </div>
    <label class="range">专家 2 的分数为 {{ z.toFixed(2) }}
      <input v-model.number="z" type="range" min="-2" max="2" step="0.05">
    </label>
    <div aria-live="polite">
      <div class="slope-grid"><span v-for="s in ['专家','分数','投影','权重','梯度']" :key="s">{{s}}</span></div>
      <div v-for="(r,i) in result.rows" :key="i" class="slope-grid tile" :class="{on:r.active}">
        <span>{{ i }} {{ r.active ? '✓' : '' }}</span><span>{{ r.z }}</span><span>{{ v[i] }}</span>
        <span>{{ r.w.toFixed(3) }}</span><span>{{ result.tie?'—':r.grad.toFixed(3) }}</span>
      </div>
      <div class="summary">输出投影 <span class="readout">{{ result.out.toFixed(4) }}</span>
        <div v-if="result.tie">入选边界同分，图中取编号较小者。此处没有双侧导数。</div>
        <div v-else-if="k===1&&local">唯一入选者占 100%，分数在局部没有影响。</div>
        <div v-else>{{local?'未入选者不参与分母。':'未入选者也能改变分母。'}} 梯度是对各自分数的偏导。</div>
      </div>
    </div>
    <figcaption>✓ 表示入选。投影列为固定的专家输出沿上游梯度的内积。滑动到 0（Top-2）或 1（Top-1）附近，可比较边界两侧。</figcaption>
  </figure>
</template>
<style scoped>
.slope-grid{display:grid;grid-template-columns:.88fr .9fr .85fr 1fr 1.25fr;text-align:center;margin:.3rem 0;align-items:center}
@media(max-width:520px){.slope-grid{font-size:.74rem}}
</style>
