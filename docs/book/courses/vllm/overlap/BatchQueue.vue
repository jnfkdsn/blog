<script setup>
import './overlap.css'
import {computed,ref} from 'vue'
const cap=ref(2), n=ref(1)
const steps=computed(()=>{
 const d=cap.value, q=[], out=[]
 for(let i=1;i<=5+2*d-1;i++){
   const submit=i<=5+d?i:null
   if(submit!==null)q.push(submit)
   const during=q.slice()
   const take=(d===1 || q.length===d || !submit)?q.shift():null
   if(!during.length)break
   out.push({submit,during,take,after:q.slice()})
 }
 return out
})
const row=computed(()=>steps.value[n.value])
const label=i=>i?i>5?'决定 '+i+' · 零行':'决定 '+i+' · '+(i===1?16:1)+' 行':'无'
const answer=[6602,11,7728,11,323]
</script>

<template>
<figure class="ve" data-demo="BatchQueue">
<div class="controls"><button v-for="(t,i) in ['同步','深度 2','深度 3']" :key="i" :aria-pressed="cap===i+1" @click="cap=i+1;n=1">{{t}}</button></div>
<div class="controls"><button v-for="(_,i) in steps" :key="i" :aria-pressed="n===i" @click="n=i">第 {{i+1}} 次</button></div>
<div aria-live="polite">
<div class="subtitle"><b>本次提交</b><span>{{label(row.submit)}}</span></div>
<div class="box">
<div class="dim">{{cap===1?'直接处理本次决定':'取回之前 · 左边最早'}}</div>
<div class="rack">
<span v-for="i in row.during" :key="i" class="cell" :class="{active:i===row.take}">{{label(i)}}</span>
</div>
<div v-if="row.take">确认 {{row.take}}　<span class="label">{{row.take<=5?'交付 '+answer[row.take-1]:'无新增编号'}}</span></div>
<div v-else class="extra">先返回，尚未确认任何批次</div>
</div>
<div class="subtitle"><b>返回时未确认的决定</b>{{row.after.join('、')||'无'}}</div>
</div>
<figcaption>serial、pair、deep 三组记录。同步组没有批次队列。每组在最终输出后继续驱动至清理完成，绿色标出本次确认的决定。</figcaption>
</figure>
</template>
