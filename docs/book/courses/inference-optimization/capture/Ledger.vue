<script setup>
import {computed,ref} from 'vue'
import report from '../../../../../examples/inference-optimization/results/capture/qwen.json'
import './panels.css'
const [old, now]=report.data.schedule.turns
const row=ref(3)
const diffs=report.data.attention.discard
const name=i=>now.names[now.layout[0].slice(1).findIndex(end=>end>i)]
const reach=computed(()=>Array.from({length:now.pos[row.value]+1},(_,i)=>{
 const p=now.pages[now.names.indexOf(name(row.value))][Math.floor(i/16)]
 const at=([page,slot])=>page===p && slot===i%16
 return {p, s:i%16, kind:now.writes.some(at)?'新写':old.writes.some(at)?'上轮写':'更早'}
}))
const active=computed(()=>reach.value.filter(x=>x.kind==='上轮写'))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">第二轮的一个查询还能读到哪些首轮写入？</div>
  <div class="controls">
   <button v-for="(pos,i) in now.pos" :key="i" :aria-pressed="row===i" @click="row=i">{{name(i)}} · 位置 {{pos}}</button>
  </div>
  <div class="canvas">
   <small>每格上方是物理页 / 槽，按逻辑位置排序</small>
   <div class="history">
    <div v-for="(v,i) in reach" :key="i" :class="{old:v.kind==='上轮写'}">
      {{v.p}} / {{v.s}}<br>{{v.kind}}
    </div>
   </div>
   <div class="meter">上轮写入仍被读取的槽　<b>{{active.map(x=>'('+x.p+', '+x.s+')').join('、')||'无'}}</b></div>
  </div>
  <div class="result" aria-live="polite">丢弃首轮写入后，这一行有 <b>{{diffs[row].changed}} / 2048</b> 个分量变化，最大绝对差 {{diffs[row].max_abs}}。</div>
 </div>
 <figcaption>“更早”指两轮开始前已经存在的历史。只列该查询可见的位置，故障对照的数值取自首层 GPU 实验。</figcaption>
</figure>
</template>
<style scoped>
.history{display:grid;grid-template-columns:repeat(auto-fit,minmax(56px,1fr));gap:4px;margin:8px 0}
.history div{padding:4px 2px;text-align:center;background:var(--box);border-radius:4px;font-size:13px}
.history .old{color:var(--tone);background:var(--sel);border:1px solid var(--tone);font-weight:650}
</style>
