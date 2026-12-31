<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["242 · 整份","245 · 整份","242 · 分段"]
const cap=computed(()=>pick.value===1?245:242)
const ep=computed(()=>pick.value===2?2:5)
const start=computed(()=>pick.value===0?56:52)
const rows=computed(()=>[['右到左 KV',0,56],['左到右 KV',0,52],['左到右专家',start.value,start.value+5]])
</script>

<template>
  <figure class="di cp ep" data-demo="JointBudget">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="state">可用 {{cap-236}} · 同时暂存需 {{4+ep}}</div>
    <template v-for="[label,a,b] in rows" :key="label">
      {{label}} · {{a}}–{{b}}
      <div class="ruler"><i :class="{alt:a>0}" :style="{left:a/61*100+'%',width:(b-a)/61*100+'%'}"></i></div>
    </template>
    <div class="readout" aria-live="polite">{{['互斥后至少要 61 拍，超出一拍。','峰值 245，两项都按时。','同时暂存只需 6，两项都按时。'][pick]}}</div>
    <figcaption>横轴 0–61 拍，到达期限为 60。上方数字为左侧容量单位数，常驻 236 已扣除。</figcaption>
  </figure>
</template>
