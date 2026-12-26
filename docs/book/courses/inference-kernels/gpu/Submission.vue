<script setup>
import {ref,computed} from 'vue'
import system from '../../../../../examples/inference-kernels/results/nsys.json'
import torch from '../../../../../examples/inference-kernels/results/submission.json'
import './panels.css'

const n=ref(2)
const active=ref('PyTorch')
const names={python:'Python 循环',cpp:'C++ 循环'}
const width=500000
const us=x=>(x/1000).toFixed(3)
const mark=([start,len])=>({left:start*100/width+'%',width:len*100/width+'%'})
const current=computed(()=>Object.entries(active.value==="PyTorch"?torch:system).map(([k,r])=>{
  const pair=r.pairs[n.value-1],prev=r.pairs[n.value-2]
  return {k,r,pair,gap:prev?pair.gpu[0]-prev.gpu[0]-prev.gpu[1]:0}
}))
</script>

<template>
 <figure class="ker sub">
  <div class="panel">
   <div class="top">同样的 16 次启动<span class="label">每段从自己的标记开始计时</span></div>
   <div class="options"><button v-for="source in ['PyTorch','Nsight Systems']" :key="source" :aria-pressed="source===active" @click="active=source">{{source}}</button></div>
   <label class="line">选择第 {{n}} 次<input type="range" min="1" max="16" v-model.number="n"></label>
   <section v-for="{k,r,pair,gap} in current" :key="k">
    <div class="line"><strong>{{names[k]}}</strong><b class="num">关联号 {{pair.id}}</b></div>
    <div aria-hidden="true">
     <div class="axis"><span>0</span><span>250</span><span>500 μs</span></div>
     <div v-for="row in ['api','gpu']" :key="row" class="lane">
      <span>{{row==='api'?'CPU':'GPU'}}</span>
      <div class="rail">
       <i v-if="row==='api'" class="wait" :style="mark(r.sync)"/>
       <i v-for="(q,j) in r.pairs" :key="q.id" :style="mark(q[row])" :class="{pick:j===n-1}"/>
      </div>
     </div>
    </div>
    <div class="note" aria-live="polite">
     启动调用 {{us(pair.api[0])}}–{{us(pair.api[0]+pair.api[1])}} μs<br>
     设备执行 {{us(pair.gpu[0])}}–{{us(pair.gpu[0]+pair.gpu[1])}} μs<br>
     <span v-if="n>1">与上个内核相隔 {{us(gap)}} μs</span><span v-else>本组的第一个内核</span><br>
     主机同步 {{us(r.sync[0])}}–{{us(r.sync[0]+r.sync[1])}} μs，耗时 {{us(r.sync[1])}} μs
    </div>
   </section>
  </div>
  <figcaption>两种采集分进程进行。橙色标出同一次启动和执行。浅灰斜纹是主机的同步调用。空白只表示这两条轨道上没有选中的活动。窄屏将极短的区间至少画成一个像素，精确值见图内读数。</figcaption>
 </figure>
</template>
<style scoped>
.sub input{flex:1;min-width:100px}
.sub section{padding-top:4px;border-top:1px solid var(--edge);margin-top:12px}
.sub .lane{display:grid;grid-template-columns:40px 1fr;align-items:center;font-size:12px}
.sub .rail{height:16px;background:var(--vp-c-bg-soft);position:relative}
.sub .axis{margin-left:40px;display:flex;justify-content:space-between;color:var(--hint);font-size:12px}
.sub i{position:absolute;height:100%;min-width:1px;top:0;background:var(--ac)}
.sub .pick{background:var(--amber);z-index:1;outline:1px solid var(--amber)}
.sub .wait{background:repeating-linear-gradient(110deg,transparent 0 3px,var(--hint) 3px 4px);opacity:.55}
.sub .note{font-size:13px}
</style>
