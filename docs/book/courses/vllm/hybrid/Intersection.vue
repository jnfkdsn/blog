<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const windows=ref([1,2,4,5])
const states=ref([2,4])
const has=(a,i)=>a.includes(i)
const fits=(i)=>windows.value.includes(i)&&(i===1||windows.value.includes(i-1))
const prev=(x,yes)=>{while(x>0&&!yes(x))x--;return x}
const both=computed(()=>{
  let u=5, trace=[]
  do {
    let v=prev(u,fits), w=prev(v,i=>states.value.includes(i))
    trace.push([u,v,w])
    if(w===u) break
    u=w
  }while(u>=0)
  return {trace,common:u*4,naive:4*Math.min(prev(5,fits),prev(5,i=>states.value.includes(i)))}
})
function toggle(set,i){
 const n=set.indexOf(i)
 if(n<0)set.push(i)
 else set.splice(n,1)
}
function reset(){windows.value=[1,2,4,5];states.value=[2,4]}
</script>

<template>
<figure class="ve hy" data-demo="Intersection">
<div class="hy-row"><strong>全注意力完整 · 上限 20</strong><button @click="reset">恢复原例</button></div>
<div v-for="(set,j) in [windows,states]" :key="j">
<span>{{j?'递推 · 点选保留的快照':'滑窗 · 点选保留的页'}}</span>
<div class="hy-grid" style="--count:5"><button v-for="i in 5" :key="i" :aria-pressed="has(set,i)" :aria-label="j?'长度 '+(4*i)+' 的快照':'滑窗页 '+i" @click="toggle(set,i)">{{j?'存 ':'页 '}}{{j?4*i:i}}</button></div>
</div>
<div aria-live="polite">
<div class="hy-row"><span>独立查找取最小值 {{both.naive}}</span><strong class="hy-value">共同恢复 {{both.common}}</strong></div>
<div v-for="(row,j) in both.trace" :key="j" class="hy-note" :class="{ok:row[0]===row[2]}">第 {{j+1}} 轮　{{row[0]*4}} → 滑窗 {{row[1]*4}} → 递推 {{row[2]*4}}</div>
</div>
<figcaption>每页 4 项。滑窗宽 6，每次重新找一段连续历史。全注意力只在第一轮查一次，绿色侧线表示本轮上限稳定。</figcaption>
</figure>
</template>
