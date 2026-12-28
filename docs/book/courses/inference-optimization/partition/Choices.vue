<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
import data from '../../../../../examples/inference-optimization/results/partition/choices.json'
const i=ref(0)
const result=computed(()=>data.data[['stock','mixed','template'][i.value]])
const menu=computed(()=>result.value.offered[0])
const lib=computed(()=>menu.value.filter(item=>item.kind==='ExternKernelCaller').length)
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">固定投影尺寸，改变模板的入选条件</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['原筛选','放宽设备筛选','放宽后只用模板']" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div>
    <div class="canvas">
  <div>交给选择器的 {{menu.length}} 项　库 {{lib}}，模板 {{menu.length-lib}}</div>
  <div class="candidates"><div v-for="m in menu" :key="m.name" :class="{external:m.kind==='ExternKernelCaller'}">{{m.kind==='ExternKernelCaller'?'库':'模'}}</div></div>
  <div class="note">{{result.intervention?'诊断实验，临时改变 is_big_gpu 的返回值。':'24 个 SM，沿用框架的设备筛选。'}}</div>
</div>
<div class="result" aria-live="polite">包装函数使用 {{i===0?'extern_kernels.mm':'Triton 模板'}}，设备启动 {{result.kernels.length}} 次。<div v-for="(k,j) in result.kernels" :key="j" class="codeval">{{k.name}} ({{k.grid.join(',')}})</div></div>
  </div>
  <figcaption>来自同一输入的三次独立编译。每个小格是一种候选，模板实例的分块和流水参数可以不同。</figcaption>
</figure>
</template>

<style scoped>
.candidates{display:flex;gap:3px;flex-wrap:wrap;margin:.6rem 0}.candidates div{background:var(--sel);color:var(--tone);font-size:12px;border-radius:4px;padding:4px}.candidates .external{background:var(--tone);color:var(--vp-c-bg)}
</style>
