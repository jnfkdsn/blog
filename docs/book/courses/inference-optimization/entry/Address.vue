<script setup>
import {ref,computed} from 'vue'
import './diagrams.css'
const mode=ref(0)
const vals=[[11,30,21806,25],[15,14,15,16]].flat()
const views=[['ids',0,[4],[1]],['pos',4,[1,4],[4,1]],['第 0 列',0,[2],[4]],['第 1 列',1,[2],[4]]]
const v=computed(()=>views[mode.value])
const slots=computed(()=>Array.from({length:v.value[2].at(-1)},(_,i)=>v.value[1]+i*v.value[3].at(-1)))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">第一轮 · 同一个 64 字节缓冲中的四种视图</div>
  <div class="controls"><button v-for="(item,i) in views" @click="mode=i" :aria-pressed="mode===i">{{item[0]}}</button></div>
  <div class="series memory">
    <div v-for="(n,i) in vals" :class="{on:slots.includes(i)}"><b>{{n}}</b><br>+{{i*8}} B</div>
  </div>
  <div class="result" aria-live="polite">形状 [{{v[2].join(', ')}}]，步长 [{{v[3].join(', ')}}]，起始偏移 {{v[1]}}。读取元素 {{slots.join('、')}}。</div>
 </div>
 <figcaption>方格下方是相对存储起点的字节位移。按列读取时，两个连续的逻辑元素在物理上相距 32 字节。</figcaption>
</figure>
</template>
<style scoped>
.memory>div{border-radius:5px;background:var(--box);font-size:12px;border:1px solid transparent}
.memory .on{color:var(--tone);background:var(--sel);border-color:var(--tone)}
.memory b{font-size:14px}
</style>
