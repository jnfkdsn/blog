<script setup>
import "./context.css"
import { ref, computed } from "vue"
import saved from "../../../../../examples/distributed-inference/context/results/1.json"
const mode=ref(0)
const r=computed(()=>{
 const [s,p,...xs]=[[43,5,0],[43,4,5,0],[18,0,4,5,0],[18,3,4,5,0]][mode.value]
 const states=[s];let last=p
 for(const x of xs){ states.push(2*states.at(-1)+last+x);last=x }
 return {s,p,xs,states}
})
</script>

<template>
  <figure class="di cp" data-demo="MixedCut">
    <div class="choose"><button v-for="(s,i) in ['拼接不同步的快照','从 4 重放','只传递推值','传完整边界']" :key="s" :aria-pressed="i===mode" @click="mode=i">{{s}}</button></div>
    <div class="pair"><div>入口递推状态<br><b>{{r.s}}</b></div><div>入口窗口尾值<br><b>{{r.p}}</b></div></div>
    <div class="legend">后续输入 {{r.xs.join('、')}}</div>
    <div class="path"><span v-for="(s,j) in r.states" :key="j">{{j?'→ ':''}}{{s}}</span></div>
    <div class="readout" aria-live="polite">得到 {{r.states.at(-1)}}。{{r.states.at(-1)===saved.segment.states.at(-1)?'与双进程记录一致。':'偏差来自入口状态。'}}</div>
    <figcaption>按当前选择逐步计算。正常分支从第 3 项结束后的边界出发，实测后半段依次得到 {{saved.segment.states.join('、')}}。</figcaption>
  </figure>
</template>
