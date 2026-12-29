<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const pick=ref(2)
const requests=[
 {name:'A',base:14, a:2,slots:'30、31、64 → 65'},
 {name:'B',base:16, a:1,slots:'80、81、82 → 82'},
 {name:'C',base:15, a:0,slots:'63、96、97 → 96'}]
const r=computed(()=>requests[pick.value])
const phase=ref(2)
const values=computed(()=>{
 const {base:l,a}=r.value
 return [[l,l+3,l+3,4,2],[l+1,l+6,6,6,2],[l+2+a,l+4+a,3,3,1]][phase.value]
})
</script>

<template>
<figure class="ve vc gen" data-demo="AdvanceLedger">
<div class="controls"><button v-for="(s,i) in requests" :key="i" :aria-pressed="pick===i" @click="pick=i">{{s.name}} · 通过 {{s.a}}</button></div>
<div class="controls"><button v-for="(s,i) in ['安排第二轮','确认第二轮前','确认第二轮后']" :key="s" :aria-pressed="phase===i" @click="phase=i">{{s}}</button></div>
<div aria-live="polite">
<div class="trace"><span v-for="(s,i) in ['已知长度','预订长度','在途输入','输出占位','在途步数']" :key="s" class="slot">{{s}}<b class="metric">{{values[i]}}</b></span></div>
<div class="lane safe">已确认的计算进度　{{values[1]}} − {{values[2]}} = {{values[1]-values[2]}}</div>
<div v-if="phase===2" class="flow"><div class="lane">设备第二轮后　{{r.base}} + 3 − {{2-r.a}} = {{r.base+1+r.a}}</div>
<div class="box">第二轮写槽 → 下一轮首槽<br/>{{r.slots}}</div></div></div>
<figcaption>三个时刻分别取自第二轮的 plan、before 和 publish.state。预订包含尚未回到主机的工作。</figcaption>
</figure>
</template>
