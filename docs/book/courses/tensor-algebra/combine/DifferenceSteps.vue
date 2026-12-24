<script setup>
import { ref, computed } from 'vue'
import '../unit.css'
const exp=ref(26)
const m=computed(()=>2**exp.value)
const a=computed(()=>m.value-1)
const b=computed(()=>2-m.value)
const fa=computed(()=>Math.fround(a.value))
const fb=computed(()=>Math.fround(b.value))
const total=computed(()=>Math.fround(fa.value+fb.value))
const rows=computed(()=>[
  ['M − 1',a.value,fa.value],
  ['2 − M',b.value,fb.value],
  ['两项相加',a.value+b.value,total.value],
  ['直接相减',1,1]
])
</script>
<template>
  <figure class="ta-figure" aria-label="改变中间水位并逐步核对舍入">
    <div class="ta-label">输入 [1, M, 2]，改变 M 的大小</div>
    <div class="ta-bar">
      <button v-for="e in [24,25,26,27]" :key="e" :aria-pressed="e===exp" @click="exp=e">2<sup>{{ e }}</sup></button>
    </div>
    <div class="calc">
      <small>运算</small><small>精确整数</small><small>逐步 FP32</small>
      <template v-for="[name,x,y] in rows" :key="name">
        <span>{{ name }}</span>
        <span>{{ x }}</span>
        <b :class="x!==y?'ta-alt':'ta-hit'">{{ y }}</b>
      </template>
    </div>
    <figcaption class="ta-note" aria-live="polite">
      M = {{ m }}，下方相邻两个数相差 {{ 2**(exp-24) }}。{{ total===1?'两个差都能精确保存。':'第一项丢掉了减去的 1。' }} 两个差相加得到 {{ total }}。
    </figcaption>
  </figure>
</template>
<style scoped>
.calc{display:grid;grid-template-columns:1fr 1.12fr 1.12fr;gap:4px;align-items:center;text-align:right;line-height:1.75}
.calc>*:nth-child(3n+1){text-align:left}
.calc b{padding:2px 4px;border-radius:4px}
@media(max-width:430px){.calc{font-size:12px}}
</style>
