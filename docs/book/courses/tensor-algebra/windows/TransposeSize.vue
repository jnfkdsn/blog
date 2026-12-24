<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const p=ref(0), q=ref(0)
const n=computed(()=>5-2*p.value+q.value)
const band=computed(()=>Array.from({length:n.value+2*p.value},(_,j)=>{
  const i=j-p.value
  const parts=[[8,-4,12][j],[-2,1,-3][j-2]]
  return {i,parts,ok:i>=0&&i<n.value,sum:(parts[0]??0)+(parts[1]??0)}
}))
</script>
<template>
  <figure class="ta-figure">
    <figcaption>转置的两行贡献 · 步长 2</figcaption>
    <div class="ta-bar" role="group" aria-label="两侧各填充">
      每侧填充 p
      <button v-for="v in [0,1]" :key="v" @click="p=v" :aria-pressed="p===v">{{ v }}</button>
    </div>
    <div class="ta-bar" role="group" aria-label="余数">
      output_padding
      <button v-for="v in [0,1]" :key="v" @click="q=v" :aria-pressed="q===v">{{ v }}</button>
    </div>
    <div class="bands" :style="{'--n':band.length}">
      <span></span>
      <div v-for="c in band" :key="c.i" :class="c.ok?'':'outside'">
        <small>{{ c.ok?'位 '+c.i:'补零' }}</small>
        <span v-for="(v,t) in c.parts" :key="t" :class="v===undefined?'':'ta-hit'">{{ v??'·' }}</span>
        <b :class="c.ok?'ta-alt':''">{{ c.ok?c.sum:'舍' }}</b>
      </div>
      <div class="labels"><small>坐标</small><span>窗 0</span><span>窗 1</span><b>合计</b></div>
    </div>
    <div class="ta-note" aria-live="polite">
      返回 {{ n }} 格。{{ p===1 ? (q?'原坐标 3 也在信号内，得到 −3。':'窗 1 的 −3 在右侧补零区，舍去。') :
      (q?'位置 5 也属于输入，但没有窗口覆盖，结果为零。':'两个窗口恰好覆盖全部五格。') }}
    </div>
  </figure>
</template>
<style scoped>
.bands {position:relative;display:grid;grid-template-columns:3em repeat(var(--n),minmax(0,1fr));gap:3px;text-align:center;font-size:13px}
.bands div {display:grid;grid-template-rows:repeat(4,32px);gap:4px;align-items:stretch}
.bands div>* {display:grid;place-items:center;border-radius:4px}
.bands .labels {position:absolute;left:0;top:0}
.outside {background:var(--vp-c-default-soft);border-radius:4px}
.outside span {text-decoration:line-through}
</style>
