<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0)
const cases=[[3,3,1],[3,4,1],[3,null,1],[5,2,1],[3,3,2]]
const row=computed(()=>cases[i.value])
const checks=computed(()=>[row.value[0]<=4,row.value[1]!==null&&row.value[1]<=3,row.value[2]===1])
const mode=computed(()=>checks.value.every(Boolean)?'FULL':checks.value[2]?'PIECEWISE':'NONE')
</script>

<template>
<figure class="ve vc" data-demo="Compatibility">
<div class="controls"><button v-for="(s,j) in ['全部满足','查询长 4','长度未知','五条请求','两个微批']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="box">
 <strong>总行数 8 · {{row[0]}} 条请求 · 最长查询 {{row[1]??'未知'}} · {{row[2]}} 个微批</strong>
 <div class="flow"><div v-for="(s,k) in ['最多 4 条请求','最长查询已知且不超过 3','一个微批']" :key="s" class="lane" :class="checks[k]?'safe':'warn'">FULL　{{s}} · {{checks[k]?'通过':'未通过'}}</div>
 <div class="lane" :class="checks[2]?'safe':'warn'">PIECEWISE　一个微批 · {{checks[2]?'通过':'未通过'}}</div></div>
 <div class="label" aria-live="polite">分派结果 {{mode}}</div>
</div>
<figcaption>人为构造两个八行候选，均未启用 LoRA。显示真实分派函数的返回值，没有捕获这两张图。</figcaption>
</figure>
</template>
