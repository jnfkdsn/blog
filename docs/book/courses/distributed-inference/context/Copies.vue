<script setup>
import "./context.css"
import { ref, computed } from "vue"
const model=ref(0),way=ref(0)
const x=computed(()=>[
 [32768,32768,'1024 MiB / 1024 MiB',16384,16384,'512 MiB / 512 MiB'],
 [108,108,'3024 KiB / 3024 KiB',112,104,'3136 KiB / 2912 KiB'],
 [32769,32769,'16777728 B / 16777728 B',16385,16384,'8389120 B / 8388608 B']][model.value])
const start=computed(()=>way.value*3)
</script>

<template>
  <figure class="di cp" data-demo="Copies">
    <div class="choose"><button v-for="(s,i) in ['GQA · 16 卡','Qwen3 · 27 项','单 KV 头']" :key="s" :aria-pressed="i===model" @click="model=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['按头供给','按位置分']" :key="s" :aria-pressed="i===way" @click="way=i">{{s}}</button></div>
    <div class="legend">选两个进程。条长为各自持有的（位置，头）对数，同一模型下尺度固定。</div>
    <div class="bars"><template v-for="r in [0,1]" :key="r">
    <span>秩 {{r}}</span><div class="bar"><i :class="{extra:r}" :style="{width:(100*x[start+r]/Math.max(x[0],x[3]))+'%'}"></i></div><b>{{x[start+r]}}</b>
    </template></div>
    <div class="readout" aria-live="polite">每层 {{x[start]}} / {{x[start+1]}} 对<br>全部示例层合计 {{x[start+2]}}<br>复制倍数 {{way||model===1?1:2}}</div>
    <figcaption>GQA 取一对共享同一头的进程，64 层 BF16。Qwen3 使用 28 层 FP32，单头算例为一层 FP32。只计有效载荷。</figcaption>
  </figure>
</template>
