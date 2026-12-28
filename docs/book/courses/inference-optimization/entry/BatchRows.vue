<script setup>
import {ref,computed} from 'vue'
import data from '../../../../../examples/inference-optimization/results/model.json'
import './diagrams.css'
const round=ref(0), row=ref(2)
const batch=computed(()=>data.schedule.turns[round.value])
function decode(i) {
 const t=batch.value,b=t.layout[0],j=b.findIndex(x=>x>i)-1
 return {name:t.names[j],start:b[j],used:t.inputs[t.names[j]].length-b[j+1]+b[j],index:i-b[j]}
}
const d=computed(()=>decode(row.value))
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">请求边界与批内位置</div>
  <div class="controls"><button v-for="(text,i) in ['第一轮 · A 和 B','第二轮 · C 和 A']" :aria-pressed="round===i" @click="round=i">{{text}}</button></div>
  <div class="readout">行边界 [{{batch.layout[0].join(', ')}}]<span class="note">点击任意一行</span></div>
  <div class="series">
   <button v-for="(v,i) in batch.ids" :aria-pressed="row===i" @click="row=i">行 {{i}}<br><b>{{v}}</b><br>{{decode(i).name}}[{{batch.pos[i]}}]</button>
  </div>
  <div class="result" aria-live="polite">行 {{row}} 属于 {{d.name}}。段首为 {{d.start}}，段内下标 {{row}} − {{d.start}} = {{d.index}}。已有 {{d.used}} 个位置，本行位置是 {{d.used}} + {{d.index}} = <b>{{d.used+d.index}}</b>。</div>
 </div>
 <figcaption>切换轮次时保持批内行不动。第 3 行两次的位置都是 16，却分属不同请求。</figcaption>
</figure>
</template>
