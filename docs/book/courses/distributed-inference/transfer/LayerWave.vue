<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["单槽 · 传 3","双槽 · 传 3","单槽 · 传 7","双槽 · 传 7"]
const rows=computed(()=>{
 const slots=pick.value%2+1, x=pick.value<2?3:7
 const free=[0,0], times=[]
 let wire=0,cpu=0
 for(let i=0;i<4;i++){
   const a=Math.max(free[i%slots],wire)
   wire=a+x
   const b=Math.max(wire,cpu)
   free[i%slots]=b+1
   cpu=b+5
   times.push([a,wire,b,cpu])
 }
 return times
})
const bar=(l,r)=>({left:l/36*100+'%',width:(r-l)/36*100+'%'})
</script>

<template>
  <figure class="di cp ep" data-demo="LayerWave">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">统一横轴 0–36 拍 · 每行一组</div>
    <template v-for="([a,f,b,c],i) in rows" :key="i">
      组 {{i}} · 传 {{a}}–{{f}} · 本地 {{b}}–{{c}}
      <div class="ruler"><i :style="bar(a,f)"></i><i class="alt" :style="bar(b,c)"></i></div>
    </template>
    <div class="readout" aria-live="polite">结束于 {{rows[3][3]}} 拍。链路中间空闲 {{rows[3][1]-4*(pick<2?3:7)}} 拍。</div>
    <figcaption>前段为传输，后段为本地安装 1 拍与计算 4 拍。上一组安装结束后，接收槽即可重新使用。</figcaption>
  </figure>
</template>
