<script setup>
import {computed, ref} from 'vue'
import '../capture/panels.css'
import model from '../../../../../examples/inference-optimization/results/model.json'
import groups from '../../../../../examples/inference-optimization/results/partition/groups.json'

const original = model.schedule.turns[1]
const swapped = model.controls.reverse_turn
const mode = ref(1)
const order = computed(()=>mode.value===0 ? original : swapped)
const perm = computed(()=>mode.value===0 ? [0,1,2,3] : [3,0,1,2])
const writes = computed(()=>mode.value===1 ? perm.value.map(i=>original.writes[i]) : order.value.writes)
const pages = computed(()=>mode.value===1 ? [...original.pages].reverse() : order.value.pages)
const layout = computed(()=>mode.value===0 ? groups.second_turn.skipped_reorder : groups.second_turn.grouped)
const requests = computed(()=>Array.from(order.value.names))
const delivery = computed(()=>Array.from(original.names,n=>order.value.delivered[order.value.names.indexOf(n)]))
function owner(i){
  return order.value.names[order.value.layout[0].findIndex(b=>b>i)-1]
}
</script>

<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">第二轮 · 从请求顺序追到 KV 写槽和返回编号</div>
  <div class="controls">
    <button type="button" v-for="(label,i) in ['原批 C、A','只换序，保留页号','先换序，再分新页']"
      :key="label" :aria-pressed="mode===i" @click="mode=i">{{label}}</button>
  </div>
  <div class="canvas">
    <div class="readout">新查询行指针 <b>[{{order.layout[0].join(', ')}}]</b></div>
    <div class="lanes">
      <div v-for="(old,i) in perm" :key="i" :class="{a:owner(i)==='A'}">
        <small>原行 {{old}} ↓</small>
        <b>行 {{i}}</b>
        <span>{{owner(i)}}[{{order.pos[i]}}]</span>
        <span>{{order.ids[i]}}</span>
        <small>页 {{writes[i][0]}}</small><small>槽 {{writes[i][1]}}</small>
        <strong>{{order.take.includes(i)?'取行':'·'}}</strong>
      </div>
    </div>
    <div class="readout">
      <span v-for="(n,i) in requests" :key="n">{{n}} 的页表 [{{pages[i].join(', ')}}]</span>
    </div>
    <div :class="mode?'accent':'warn'">{{mode?'先重排再分组':'故意跳过重排'}} · 解码 {{layout.split[2]}} 行，预填充 {{layout.split[3]}} 行</div>
  </div>
  <div class="result" aria-live="polite">
    <div>取行 [{{order.take.join(', ')}}] → {{requests.join('、')}} [{{order.delivered.join(', ')}}]</div>
    <div>外部 C、A [{{delivery.join(', ')}}]</div>
  </div>
  <div class="note">{{['教学前向可接受原批。这里额外把它交给要求预先分组的函数，显示违反前提的后果。','按原批的页表和返回值推演换序。A 仍在页 1 追加，C 仍在页 0。','另一次真实前向先给 A 分新页。页 2 的旧历史不动，A 从页 0 继续，C 获得页 1。'][mode]}}</div>
 </div>
 <figcaption>每列表示一个输入行，请求名后是逻辑位置，下一行是词元编号。首尾两种安排取自 Qwen3 前向，中间只做下标变换。解码与预填充行数来自 vLLM 的 CPU 分组函数。</figcaption>
</figure>
</template>
<style scoped>
.lanes{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px;text-align:center}
.lanes>div{display:flex;flex-direction:column;padding:6px 0;background:var(--vp-c-bg);border-top:3px solid var(--quiet);border-radius:5px}
.lanes .a{border-color:var(--tone);background:var(--sel)}
.lanes strong{color:var(--tone)}
.lanes small{font-size:.92em}
@media(max-width:400px){.lanes{gap:3px;font-size:12px}}
</style>
