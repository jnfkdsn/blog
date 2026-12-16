<script setup>
import {ref, computed} from 'vue'
import single from '../../../../../examples/inference-systems/results/single.json'
import merge from '../../../../../examples/inference-systems/results/merge.json'
import cancel from '../../../../../examples/inference-systems/results/cancel.json'
import scenario from '../../../../../examples/inference-systems/cases/streams.json'
const samples={single,merge,cancel}
const mode=ref('merge')
const focus=ref('A')
const trace=computed(()=>samples[mode.value])
const report=computed(()=>trace.value.summary[focus.value])
const labels={commit:'提交',send:'发送',receive:'收到',cancel:'取消',discard:'丢弃',release:'交还'}
const events=computed(()=>trace.value.events.filter(e=>e[1]===focus.value&&e[2] in labels))
function describe([,,kind,a,b]){
  if(kind==='commit')return '第 '+a+' 项 · '+b
  if(kind==='send'||kind==='receive')return '从第 '+a+' 项起 · '+b.join('、')
  if(kind==='cancel')return '撤回待发的 '+a.join('、')
  if(kind==='discard')return '本轮行 '+a
  return '缓存使用权'
}
</script>
<template>
<figure class="delivery">
  <div class="controls">
    <button type="button" v-for="(n,k) of {single:'逐项发送',merge:'合并发送',cancel:'合并中取消 A'}" :key="k" :aria-pressed="mode===k" @click="mode=k">{{n}}</button>
  </div>
  <div class="controls">
    <button type="button" v-for="n of ['A','B','C']" :key="n" :aria-pressed="focus===n" @click="focus=n">请求 {{n}}</button>
  </div>
  <div aria-live="polite">
    <div class="lanes">
      <div v-for="kind in ['commit','send','receive']" :key="kind">
        <b>{{labels[kind]}}</b>
        <div class="ruler">
          <span v-for="e in events.filter(e=>e[2]===kind)" :key="e[0]" :style="{left:e[0]/15*100+'%'}" :class="kind">{{e[0]}}</span>
        </div>
      </div>
    </div>
    <p>请求 {{focus}} 在 {{scenario.requests[focus].arrival}} ms 到达，首段在 {{report.times[0]}} ms 收到。<br>首段等待 {{report.first_ms}} ms · {{report.chunk_gaps_ms.length?'片段间隔 '+report.chunk_gaps_ms.join('、')+' ms':'仅收到一段'}}</p>
    <div class="events">
      <div v-for="(e,i) of events" :key="i" :class="e[2]">
        <span>{{e[0]}} ms</span><b>{{labels[e[2]]}}</b><span>{{describe(e)}}</span>
      </div>
    </div>
  </div>
  <figcaption>刻度是同一份教学时钟上的毫秒数。三行分别标出提交、发送与接收。事件列表给出每个片段的起始序号和 token 编号。</figcaption>
</figure>
</template>
<style scoped>
.delivery{font-size:14px;margin:20px 0;line-height:1.6}
.controls{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}
button{padding:6px 10px;border:1px solid var(--vp-c-divider);border-radius:7px}
button[aria-pressed=true]{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);border-color:var(--vp-c-brand-2);font-weight:600}
.lanes{padding:8px 20px 8px 10px;background:var(--vp-c-bg-soft);margin-top:14px;border-radius:10px}
.lanes>div{display:flex;align-items:center;height:38px;gap:18px}
.ruler{height:2px;position:relative;background:var(--vp-c-divider);flex:1}
.ruler span{position:absolute;top:50%;transform:translate(-50%,-50%);font-weight:700;font-size:12px;border-radius:6px;background:var(--vp-c-bg);height:24px;min-width:23px;text-align:center;line-height:22px;border:1px solid var(--vp-c-divider)}
.send{color:var(--vp-c-warning-1);font-weight:600}
.receive,.delivery p{color:var(--vp-c-brand-1);font-weight:600}
.delivery p{margin:8px 0}
.events div{padding:5px 8px;border-top:1px solid var(--vp-c-divider);display:grid;grid-template-columns:4.3em 3.3em 1fr}
.events .receive{background:var(--vp-c-brand-soft)}
figcaption{font-size:13px;color:var(--vp-c-text-2);margin-top:10px}
@media(max-width:450px){.delivery{font-size:12px}.ruler span{font-size:11px}.controls{gap:4px}button{padding:7px}}
</style>
