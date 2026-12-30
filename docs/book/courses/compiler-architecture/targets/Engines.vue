<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const slots=ref(1), heavy=ref(false), reverse=ref(false)
const widths=computed(()=>heavy.value?[8,2,5]:[4,5,3])
const plan=computed(()=>{
 const [u,k,d]=widths.value
 const rows=[[],[]]
 let copy=0,compute=0
 function add(i,name,duration,start){
   rows[i].push({name,start,duration})
   return start+duration
 }
 const a=copy=add(0,'U0',u,copy)
 compute=add(1,'K0',k,a)
 const c=compute
 if(!slots.value) copy=add(0,'D0',d,Math.max(copy,c))
 copy=add(0,'U1',u,copy)
 compute=add(1,'K1',k,Math.max(copy,c))
 if(slots.value&&!reverse.value) copy=add(0,'D0',d,Math.max(copy,c))
 copy=add(0,'D1',d,Math.max(copy,compute))
 if(slots.value&&reverse.value) copy=add(0,'D0',d,copy)
 return {rows,end:copy,lower:Math.max(2*(u+d),u+2*k+d)}
})
</script>
<template>
  <Diagram title="同一台复制引擎，两次请求怎样排队">
    <div class="switches">
      <button v-for="(s,i) in ['共用一个槽','两个独立槽']" :key="s" :aria-pressed="slots===i" @click="slots=i">{{s}}</button>
      <button :aria-pressed="heavy" @click="heavy=!heavy">时长 {{widths.join(' / ')}}</button>
      <button v-if="slots" :aria-pressed="reverse" @click="reverse=!reverse">{{reverse?'先下载 1':'先下载 0'}}</button>
    </div>
    <div v-for="(row,i) in plan.rows" :key="i">
      <b class="sub">{{i?'计算':'复制'}}引擎</b>
      <div class="bar">
        <span v-for="x in row" :key="x.name" :class="x.name[1]==='0'?'mark':'other'"
          :style="{left:100*x.start/plan.end+'%',width:100*x.duration/plan.end+'%'}">{{x.name}}</span>
      </div>
      <p class="sub">{{row.map(x=>x.name+' ['+x.start+', '+(x.start+x.duration)+')').join('　')}}</p>
    </div>
    <div class="note" aria-live="polite">只考虑引擎与数据依赖的下界为 {{plan.lower}}。本次完成时间为 {{plan.end}}。{{!slots?'槽要等第一次下载完才能重用。':reverse?'D0 等在 D1 后面，第一份结果需要继续保留。':'两次请求各有一份工作空间。'}}</div>
  </Diagram>
</template>
<style scoped>
.bar{position:relative;height:34px;margin:5px 0;background:repeating-linear-gradient(-45deg,transparent,transparent 3px,var(--art-line) 3px,var(--art-line) 4px)}
.bar span{position:absolute;height:100%;display:grid;place-items:center;font-size:.78rem;font-weight:600;box-sizing:border-box;box-shadow:inset 0 0 0 1px var(--art-line);white-space:nowrap;background:var(--vp-c-bg);border-radius:4px}
.bar span.mark{background:var(--art-accent);color:var(--vp-c-bg)}
.sub{margin:6px 0 11px;line-height:1.6}
</style>
