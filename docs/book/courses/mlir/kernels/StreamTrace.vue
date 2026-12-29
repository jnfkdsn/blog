<script setup>
import {ref,computed} from 'vue'
const width=ref(2), mode=ref(0), step=ref(0)
const xs=[0,0,9,5,Math.log(2)], vs=[[2,0],[0,4],[9,9],[5,5],[4,-1]]
const data=computed(()=>{
 const keep=[[1,1,0,0,1],[0,0,1,1,1],[0,0,0,0,0]][mode.value]
 const out=[]
 let m=-Infinity,d=0,u=[0,0]
 for(let i=0;i<5;i+=width.value){
  const block=xs.slice(i,i+width.value).map((x,l)=>keep[l+i]?x:-Infinity)
  const peak=Math.max(...block)
  if(peak!==-Infinity){
   const top=Math.max(m,peak), a=Math.exp(m-top)
   d*=a;u=u.map(x=>x*a);m=top
   block.forEach((x,l)=>{
    const e=Math.exp(x-m)
    d+=e
    u=u.map((y,k)=>y+e*vs[i+l][k])
   })
  }
  out.push({i,block,peak,m,d,u})
 }
 return out
})
const row=computed(()=>data.value[step.value])
const f=x=>x===-Infinity?'−∞':x===Math.log(2)?'ln 2':+x.toFixed(4)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="按块追踪空状态与覆盖范围">
    <div class="cap"><b>一行五键，按块更新摘要</b></div>
    <div class="bar"><button v-for="(s,i) in ['中间遮蔽','前两项遮蔽','全部遮蔽']" :key="s" :aria-pressed="i===mode" @click="mode=i;step=0">{{s}}</button></div>
    <div class="bar">块宽<button v-for="n in [1,2,3,4]" :key="n" :aria-pressed="width===n" @click="width=n;step=0">{{n}}</button></div>
    <div class="bar">读到<button v-for="(item,i) in data" :key="i" :aria-pressed="step===i" @click="step=i">{{'['+item.i+', '+(item.i+item.block.length)+')'}}</button></div>
    <small>本轮临时数组</small>
    <div class="cells" :style="{'--n':width}"><div v-for="j in width" :key="j" :class="j>row.block.length?'dim':row.block[j-1]===-Infinity?'edge':'on'">{{j>row.block.length?'不读':f(row.block[j-1])}}</div></div>
    <div class="state">m = {{f(row.m)}}，d = {{f(row.d)}}<br>u = ({{row.u.map(f).join('，')}})</div>
    <div class="result" aria-live="polite">{{row.peak===-Infinity?'本块全空，三个量保持不变。':'本块最大值为 '+f(row.peak)+'。'}}{{step+1===data.length?'最终输出 ('+row.u.map(x=>row.d?f(x/row.d):0).join('，')+')。':'还要读取后续块。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
