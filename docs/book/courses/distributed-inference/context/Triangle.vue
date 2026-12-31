<script setup>
import "./context.css"
import { ref, computed } from "vue"
const mode=ref(0),scene=ref(0)
const counts=computed(()=>Array.from({length:16},(_,j)=>scene.value===1?33+j:scene.value===2?Math.min(j+1,5):j+1))
function rank(j){return mode.value?Math.floor(Math.min(j,15-j)/2):Math.floor(j/4)}
const sums=computed(()=>counts.value.reduce((a,v,j)=>{a[rank(j)]+=v;return a},[0,0,0,0]))
</script>

<template>
  <figure class="di cp" data-demo="Triangle">
    <div class="choose"><button v-for="(s,i) in ['连续切分','首尾配对']" :key="s" :aria-pressed="i===mode" @click="mode=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['全新提示','已有 32 项','窗口 5']" :key="s" :aria-pressed="i===scene" @click="scene=i">{{s}}</button></div>
    <div class="legend">新增行的绝对位置 {{ scene === 1 ? '32–47' : '0–15' }} · 每格上方是进程，下方是可见键数</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)"><span v-for="(v,j) in counts" :key="j" :class="rank(j)%2?'orange':'blue'">P{{rank(j)}}<b>{{v}}</b></span></div>
    <div class="bars"><template v-for="(s,j) in sums" :key="j"><span>秩 {{j}}</span><div class="bar"><i :class="{extra:j%2}" :style="{width:(100*s/Math.max(...sums))+'%'}"></i></div><b>{{s}}</b></template></div>
    <div class="readout" aria-live="polite">{{sums.join(' / ')}}　合计 {{sums.reduce((a,b)=>a+b)}}</div>
    <figcaption>条长以最重进程为基准。窗口场景没有旧前缀，窗口包括当前项。</figcaption>
  </figure>
</template>
