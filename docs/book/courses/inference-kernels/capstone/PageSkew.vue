<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[[57,57,56,56,56,56],[6,6,12],["36.25","35.61","84.74"],null],[[169,34,34,34,34,33],[6,6,9],["85.85","83.14","39.31"],null],[[300,8,8,8,7,7],[6,11,11],["125.35","36.33","36.61"],50],[[321,2,3,5,3,4],[6,11,11],["129.56","43.65","39.42"],54]]
const id=ref(0),r=computed(()=>data[id.value])
</script>
<template>
<figure class="ker cs-pageskew">
 <div class="panel">
  <div class="top">固定 338 页，逐步加长一条请求<span class="label">六条请求共 5355 个位置</span></div>
  <div class="options"><button v-for="(b,i) in data" :aria-pressed="id===i" @click="id=i">最长 {{b[0][0]}} 页</button></div>
<div v-for="(p,i) in r[0]" :key="i" class="one"><span>{{i+1}}</span><div class="strip"><i :style="{width:100*p/321+'%'}"/></div><b>{{p}}</b></div>
<div class="metrics"><span v-for="(k,i) in ['默认','候选','强制 54 页']" :key="k">{{k}}<b>{{r[2][i]}}</b>{{r[1][i]}} 项</span></div>
  <div class="answer" aria-live="polite">{{r[3]?'候选按 '+r[3]+' 页切分。':'候选退回默认计划。'}}{{id===1?'此时强制 54 页更快，说明触发条件也有遗漏。':id===0?'强制切分让每条请求都增加一个很短的尾段。':'六个任务中原本只有一项特别长。'}}</div>
 </div>
 <figcaption>横条为各请求页数。数字为热态时间中位数，单位微秒。任务数尚未乘键值头数。</figcaption>
</figure>
</template>
<style scoped>
.one{display:grid;grid-template-columns:18px 1fr 38px;align-items:center;margin:5px 0}.one b{text-align:right}
</style>
