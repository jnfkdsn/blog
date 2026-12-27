<script setup>
import '../gpu/panels.css'
import {computed,ref} from 'vue'
const select=ref(0), batch=ref(0), m=64
const labels=['拼接网格','各请求已对齐','各请求已做 37 行']
const plan=computed(()=>{
 const lens=batch.value?[...Array(124).fill(33),4]:[65,31,129]
 let pos=0,blocks=[],last=[]
 for (const [i,n] of lens.entries()){
   let j=0
   while(j<n){
    const offset=[pos,j,37+j][select.value]
    const take=Math.min(m-offset%m,n-j)
    blocks.push({id:blocks.length,start:pos,end:pos+take,n:take,i})
    j+=take;pos+=take
   }
   last.push(blocks.length-1)
 }
 return {blocks,last,pos,used:(pos/blocks.length/m*100).toFixed(1)}
})
</script>
<template>
<figure class="ker cuts">
 <div class="panel">
  <div class="top">同一份输入的逻辑块<span class="label">每块最多 64 行</span></div>
  <div class="options"><button v-for="(s,i) of ['3 条，共 225 行','125 条，共 4096 行']" :key="i" :aria-pressed="batch===i" @click="batch=i">{{s}}</button></div>
  <div class="options"><button v-for="(s,i) of labels" :key="i" :aria-pressed="select===i" @click="select=i">{{s}}</button></div>
  <div class="metrics"><span>块数<b>{{plan.blocks.length}}</b></span><span>行槽利用率<b>{{plan.used}}%</b></span><span>每组方阵元素<b>{{plan.blocks.length*m*m}}</b></span></div>
  <div class="note">{{batch?'仅展示前四条请求':'展示所有请求'}}，实色为有效行</div>
  <div v-for="p of plan.blocks.filter(p=>p.i<4)" :key="p.id" class="cut">
    <span>块 {{p.id}} · {{'甲乙丙丁'[p.i]}}</span><div class="strip"><i :style="{width:(p.n/m*100)+'%'}"></i></div><span>[{{p.start}}, {{p.end}})</span>
  </div>
  <div class="answer" aria-live="polite">前三条请求应从块 {{plan.last.slice(0,3).join('、')}} 读取各自的末态。{{select===2?'首块最多补 27 行。':select===1?'每条请求独立从完整块开始。':'每遇拼接位置 64 的倍数就切开。'}}</div>
 </div>
 <figcaption>行槽利用率用总行数除以块数与块长的乘积。它只描述行方向的填充，未计算因果掩码和矩阵指令利用率。</figcaption>
</figure>
</template>
<style scoped>
.cut{display:grid;grid-template-columns:5em minmax(0,1fr) 6.3em;align-items:center;gap:8px;margin:4px 0;font-size:13px}
.cut span:last-child{text-align:right}
</style>
