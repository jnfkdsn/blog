<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["预填充","解码"]
const sample=computed(()=>pick.value?[[6234,6252],[6256,6272]]:[[107883,112535],[110095,112043]])
const size=([a,b])=>{
 const start=sample.value[0][0], end=Math.max(...sample.value.flat())
 return {left:100*(a-start)/(end-start)+'%',width:100*(b-a)/(end-start)+'%'}
}
</script>

<template>
  <figure class="di cp ep" data-demo="TraceWindow">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div v-for="(pair,i) of sample" :key="i">
      <div class="tally"><b>{{i?'GEMM':'分发端点'}} · 流 {{i||pick?7:16}}</b><small>{{pair[0]}} 至 {{pair[1]}}</small></div>
      <div class="ruler"><i :style="size(pair)" :class="{alt:i===1}">{{pair[1]-pair[0]}} μs</i></div>
    </div>
    <div class="readout" aria-live="polite">这两个内核交集为 {{pick?0:1948}} μs。{{pick?'中间相隔四微秒。':'整次矩阵乘落在分发区间内。'}}</div>
    <figcaption>每屏按自己的局部时间范围放大，两屏的横轴比例不同。下条只按名称和起点选择，不假定它使用了上条的结果。</figcaption>
  </figure>
</template>
