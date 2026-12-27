<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const m=ref(64)
const b=computed(()=>m.value<=64?64:128)
const mixed=computed(()=>16*8*(Math.ceil(193/b.value)+Math.ceil(63/b.value)))
const estimate=computed(()=>512*Math.ceil(m.value/b.value))
</script>
<template>
<figure class="ker estimate">
<div class="panel">
 <div class="top">选择器看到的负载和设备得到的任务<span class="label">两批的平均行数都是 64</span></div>
 <div class="options">预期行数<button v-for="n in [32,64,96,128,192,256]" :key="n" @click="m=n" :aria-pressed="m===n">{{ n }}</button></div>
 <div class="note">源码选型记录 · 块高 {{ b }}，列宽 128，{{ b===64?8:5 }} 级流水</div>
 <div v-for="[label,n] of [['模型估计',estimate],['均匀分布',512],['混合分布',mixed]]" :key="label">
  <div class="line"><b>{{ label }}</b><span>{{ n }} 项 · {{ Math.ceil(n/132) }} 轮</span></div>
  <div class="strip"><i :style="{width:n/1056*100+'%',background:label==='模型估计'?'var(--amber)':'var(--ac)'}"></i><span v-for="i in 7" :key="i" :style="{left:i*12.5+'%'}"></span></div>
 </div>
 <div aria-live="polite" class="answer">混合批比均匀批{{ mixed>512?'多':'少' }} {{ Math.abs(mixed-512) }} 项，共覆盖 {{ mixed/16*b }} 个行槽。</div>
</div>
<figcaption>每段容纳 132 项，轮数按任务数向上取整。选择预期值只改变模型的输入，真实直方图始终不变。</figcaption>
</figure>
</template>
<style scoped>
.strip{height:20px}
.strip span{position:absolute;top:0;bottom:0;border-left:2px solid var(--vp-c-bg)}
</style>
