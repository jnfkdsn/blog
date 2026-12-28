<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import modes from '../../../../../examples/inference-optimization/results/graphs/modes.json'
import repeat from '../../../../../examples/inference-optimization/results/graphs/repeat.json'
const process=ref(0), windowId=ref(1), which=ref(2)
const round=ref(1), clock=ref(0)
const sets=['static','switching','partial']
const batch=computed(()=>[modes,repeat][process.value].data[sets[windowId.value]])
const labels=['逐算子重放收益','编译后重放收益','两种收益之差','普通执行时的编译收益','整图重放时的编译收益','普通减分段','分段减整图']
const comparisons=computed(()=>windowId.value===2?labels.slice(0,5):labels)
const outcomes=['逐算子整图更快','编译后重放更快','逐算子一侧的重放收益更大','普通执行时编译版更快','重放时编译版更快','分段快于普通执行','整图快于分段']
const diffs=computed(()=>{
 const v=batch.value.values
 const t=clock.value
 return v.eager.map((row,i)=>{
   const e=row[t], c=v.compiled[i][t], g=v.graph[i][t], cg=v.both[i][t]
   if (which.value===5) return e-v.pieces[i][t]
   if (which.value===6) return v.pieces[i][t]-g
   return [e-g,c-cg,(e-g)-(c-cg),e-c,g-cg][which.value]
 })
})
const fastest=computed(()=>{
 const v=batch.value.values, t=clock.value
 return v.graph.filter((row,i)=>Object.keys(v).every(k=>k==='graph'||row[t]<v[k][i][t])).length
})
const bound=computed(()=>Math.max(...diffs.value.map(Math.abs)))
const med=computed(()=>{
 const x=[...diffs.value].sort((a,b)=>a-b), n=x.length
 return (x[n>>1]+x[(n-1)>>1])/2
})
const now=computed(()=>diffs.value[round.value-1])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">按轮比较每次平均用时的差值</div>
    <div class="controls"><button v-for="i in 2" :key="i" :aria-pressed="process===i-1" @click="process=i-1">进程 {{i}}</button></div>
    <div class="controls"><button v-for="(v,i) in ['固定输入','切换输入','切换并去掉投影']" :key="i" :aria-pressed="windowId===i" @click="if(i===2&&which>4)which=2;windowId=i;round=1">{{v}}</button></div>
    <div class="controls"><button v-for="(v,i) in ['CUDA 事件','主机墙钟']" :key="i" :aria-pressed="clock===i" @click="clock=i">{{v}}</button></div>
    <div class="controls"><button v-for="(v,i) in comparisons" :key="i" :aria-pressed="which===i" @click="which=i">{{v}}</button></div>
    <div class="readout"><span>负值 ↓</span><strong>每组 {{batch.calls}} 次 · 微秒</strong><span>正值 ↑</span></div>
    <div class="plot" aria-hidden="true">
      <div v-for="(d,i) in diffs" :key="i" :class="{chosen:round===i+1}"><i :style="{height:Math.abs(d)*48/bound+'%',bottom:(d>=0?50:50+d*48/bound)+'%',background:d>=0?'var(--tone)':'var(--alert)'}"></i></div>
    </div>
    <input type="range" min="1" :max="diffs.length" step="1" v-model.number="round" aria-label="查看测量轮次"/>
    <div aria-live="polite">
      <div class="readout"><span>第 {{round}} 轮 · {{now.toFixed(2)}}</span><span>全组中位数 {{med.toFixed(2)}}</span></div>
      <div class="result">{{diffs.filter(x=>x>0).length}} / {{diffs.length}} 轮{{outcomes[which]}}。同一窗口的 {{Object.keys(batch.values).length}} 个方案中，逐算子整图单独用时最短的有 {{fastest}} 轮。</div>
    </div>
  </div>
  <figcaption>横轴按测量轮次排列，中线为零。每次切换按最大绝对值调整纵轴。拖动可看单轮数值，重放收益用普通调用减整图，编译收益用逐算子减编译版。两种收益之差比较编译前后的重放收益。分段方案只测了包含投影的两组。</figcaption>
</figure>
</template>

<style scoped>
.plot{display:flex;height:126px;position:relative}.plot:before{content:"";position:absolute;width:100%;top:50%;border-top:1px solid var(--quiet)}.plot div{flex:1;position:relative}.chosen{background:var(--sel);outline:1px solid var(--tone)}.plot i{position:absolute;left:20%;width:60%;min-height:1px}
</style>
