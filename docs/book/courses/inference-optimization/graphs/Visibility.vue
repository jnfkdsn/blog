<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const first=ref(1)
const rows=computed(()=>[0,1,2,3].map(r=>{
  const a=r<first.value, end=a?first.value:4
  return {id:a?0:1, j:a?r:r-first.value, n:(a?1025:3073)-end+r+1}
}))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">四行查询各看得到多少个键</div>
    <div class="controls">
      <button v-for="n in [1,2,3]" :key="n" :aria-pressed="first===n" @click="first=n" type="button">{{n}} + {{4-n}}</button>
    </div>
    <div class="readout"><b>行指针 [0, {{first}}, 4]</b><span>每头有效点积</span></div>
    <div v-for="(r,i) in rows" :key="i" class="meter">
      <div class="readout"><span>行 {{i}} · 请求 {{r.id}} 的第 {{r.j}} 行</span><b>{{r.n}}</b></div>
      <div class="lane" aria-hidden="true"><i :style="{width:r.n/3073*100+'%',background:r.id?'var(--alert)':'var(--tone)'}"></i></div>
    </div>
    <div class="result" aria-live="polite">合计 {{rows.reduce((s,r)=>s+r.n,0)}} 对。末行总是看到 3073 个键。</div>
  </div>
  <figcaption>行号从 0 开始。条长以 3073 为满宽，末端相差一两个位置时请对照右边的计数。中间的 2+2 是按公式推演的另一种输入。</figcaption>
</figure>
</template>
