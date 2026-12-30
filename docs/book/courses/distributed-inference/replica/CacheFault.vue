<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const n=ref(1), bad=ref(true)
const normal=[[0,2.33e-7,1.68e-6],[5.23e-8,8.61e-7,1.57e-6],[1.32e-7,4.86e-7,2.55e-6],[1.33e-7,5.51e-7,9.53e-7]]
const fault=[[.588,2.33e-7,1.68e-6],[.579,.322,.03405],[.568,.141,.02088],[.562,.202,.0161]]
const v=computed(()=>(bad.value?fault:normal)[n.value-1])
</script>
<template>
  <figure class="di" data-demo="CacheFault">
<div class="choose"><button v-for="i in 4" :key="i" :aria-pressed="n===i" @click="n=i">长度 {{26+i}}</button></div>
<div class="choose"><button :aria-pressed="bad" @click="bad=!bad">首轮结束后翻转秩 1 的旧头</button></div>
<div class="state">秩 1 · 第 0 层 · 本地头 0
 <div class="bar"><i :class="{extra:bad}" :style="{width:2700/(26+n)+'%'}"></i><i :style="{width:100*(n-1)/(26+n)+'%'}"></i></div>
 前 27 项来自头 {{bad?7:4}}，新增 {{n-1}} 项{{n>1?'来自头 4':''}}。
</div>
<div class="pair">
 <div :class="{bad}">秩 1 四个 KV 头的整体相对误差<br><b>{{v[0]}}</b></div>
 <div :class="{bad:bad&&n>1}">注意力残差相对误差（两侧取大）<br><b>{{v[1]}}</b></div>
</div>
<div class="readout" aria-live="polite">末行 TV {{v[2]}}，选出 {{[576,3538,702,264][n-1]}}。{{bad?(n===1?'已存错，尚未读错。':'新查询读到了错误的旧历史。'):'按原头号连续追加。'}}</div>
<figcaption>上图以本地头 0 为例。下方检查全部本地键值和两侧的隐藏状态。固定同一串输入，数值取自两次实测并作舍入。长度指已经进入模型的位置数。</figcaption>
  </figure>
</template>
