<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[["1","3.736","1.041","1.91","3.09"],["2","4.893","4.748","21.19","21.58"],["4","4.728","4.679",null,null],["28","4.655","4.582","21.23","21.36"]]
const id=ref(0),r=computed(()=>data[id.value])
</script>
<template>
<figure class="ker cs-banks">
 <div class="panel">
  <div class="top">固定 28 次读取，更换地址复用距离<span class="label">每份池 20.875 MiB</span></div>
  <div class="options"><button v-for="(a,i) in data" :aria-pressed="id===i" @click="id=i">{{a[0]}} 份</button></div>
<div class="tiles"><span v-for="i in 28" :class="{same:(i-1)%Number(r[0])===0}">{{(i-1)%Number(r[0])}}</span></div>
<div v-for="(s,i) in ['默认','候选']" :key="i"><div class="line"><span>{{s}} · {{r[i+1]}} ms</span><span>{{r[i+3]===null?'未采流量':r[i+3]+' MiB / 次'}}</span></div><div class="strip"><i :style="{width:Number(r[i+1])*20+'%'}"/></div></div>
  <div class="answer" aria-live="polite">同一地址相隔 {{r[0]}} 次调用才再次使用。两条路径的总时间中位数相差 {{(Number(r[1])-Number(r[2])).toFixed(3)}} 毫秒。</div>
 </div>
 <figcaption>数字为缓存副本编号，高亮地址 0。时间取一张 28 次调用的图，显存读取取普通提交的范围均值。四份只计时。</figcaption>
</figure>
</template>
<style scoped>
.tiles{display:grid;grid-template-columns:repeat(7,1fr);gap:3px}.tiles span{font-size:13px;text-align:center;border-radius:4px;background:var(--vp-c-bg-soft)}.tiles .same{background:var(--tile);color:var(--ac);font-weight:700}
</style>
