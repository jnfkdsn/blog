<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const t=ref(129)
const lines=computed(()=>[32,64].map(m=>{
 const blocks=Math.ceil(t.value/m)
 return {m,blocks,extra:blocks*m-t.value, bytes:[blocks*512,16*t.value*m/512,m===64?t.value*2:0]}
}))
const max=computed(()=>Math.max(...lines.value.flatMap(x=>x.bytes)))
</script>
<template>
<figure class="ker costs">
 <div class="panel">
  <div class="top">16 头，K = V = 128<span class="label">单请求，单位 KiB</span></div>
  <div class="options"><button v-for="n in [1,64,128,129,512,2048]" :key="n" :aria-pressed="t===n" @click="t=n">{{n}} 行</button></div>
  <div v-for="p in lines" :key="p.m">
   <div class="note">块长 {{p.m}}　{{p.blocks}} 块，末块有 {{p.extra}} 个空位</div>
   <div v-for="(v,i) in p.bytes" :key="i" class="entry"><span>{{['入口 h','求解表 A','子逆 Ai'][i]}}</span><div class="strip"><i :style="{width:v/max*100+'%'}"></i></div><span>{{v||'无'}}</span></div>
  </div>
  <div class="answer" aria-live="polite">将块长从 32 改为 64，入口数组{{lines[0].blocks===lines[1].blocks?'大小不变':'减少 '+(lines[0].blocks-lines[1].blocks)*512+' KiB'}}。求解表增加 {{t}} KiB。</div>
 </div>
 <figcaption>同一行数下共用一把刻度。对比 128 行和 129 行，入口数组按块取整，两张求解表随实际行数增加。</figcaption>
</figure>
</template>
<style scoped>
.entry{display:grid;grid-template-columns:5em minmax(0,1fr) 4em;gap:10px;align-items:center;margin:6px 0}
.entry span:last-child{text-align:right}
</style>
