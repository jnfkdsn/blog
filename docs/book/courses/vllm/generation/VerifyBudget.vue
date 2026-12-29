<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const high=ref(false), fresh=ref(false)
const gains=[2,2.875,3.625,4.28125,4.65625]
const rates=computed(()=>gains.map((x,i)=>x/[2,high.value?4:3,high.value?4:3,5,5][i]))
const budget=computed(()=>rates.value.indexOf(Math.max(...rates.value)))
const rows=computed(()=>budget.value===0?[1,1]:fresh.value?[3,1]:[2,2])
</script>

<template>
<figure class="ve vc gen" data-demo="VerifyBudget">
<div class="controls"><button :aria-pressed="!high" @click="high=false">4 行成本为 3</button><button :aria-pressed="high" @click="high=true">4 行成本为 4</button></div>
<div aria-live="polite"><b>主机估计 · 每单位成本的输出</b>
<div class="trace" v-for="(v,j) in rates" :key="j">
<span>加 {{j}} 行</span><div style="flex:1"><span :class="['bar',{good:budget===j}]" :style="{width:v/1.3*100+'%'}"/></div>
<b>{{v.toFixed(3)}}</b></div>
<div class="box">主机选 {{budget}} 个草稿，合计 {{2+budget}} 行</div></div>
<div class="controls" style="margin-top:12px"><button :aria-pressed="!fresh" @click="fresh=false">设备 A 仍为 3/4</button><button :aria-pressed="fresh" @click="fresh=true">设备 A 降到 1/4</button></div>
<div aria-live="polite">
<div class="trace"><span v-for="(j,i) in rows" :key="i" class="slot sel">{{i?'A':'B'}} 占 {{j}} 行</span></div>
<b>设备边界 [0, {{rows[0]}}, {{2+budget}}]</b>
</div>
<figcaption>主机使用同一份较早的估计。只改设备侧 A 的第一项，不会让主机重新选择预算。</figcaption>
</figure>
</template>
