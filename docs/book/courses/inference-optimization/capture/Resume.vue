<script setup>
import { ref,computed } from 'vue'
import data from '../../../../../examples/inference-optimization/results/capture/branch-cpu.json'
import './panels.css'
const i=ref(1)
const rows=data.data[0].records
const s=computed(()=>rows[i.value])
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">停止判断两侧，分别复用了哪段代码</div>
  <div class="controls"><button v-for="(r,k) of rows" :key="k" :aria-pressed="i===k" @click="i=k">第 {{k+1}} 次 · 选出 {{r.outputs[0]}}</button></div>
  <div class="canvas">图 1　最大分量的下标 {{s.outputs[0]}}，新计数 {{s.outputs[1]}}</div>
  <div class="readout">↓ Python 取得 {{s.outputs[0]}}，从 64 继续<span class="chip">{{s.outputs[0]}} == 11 为{{s.outputs[0]===11?'真':'假'}}</span></div>
  <div class="pair">
   <div :class="{lit:s.run[1]===2}"><b>图 2 · 继续</b><br>新计数 + 1<br>{{s.run[1]===2?'得到 '+s.outputs[2]:'未调用'}}</div>
   <div :class="{lit:s.run[1]===3}"><b>图 3 · 停止</b><br>生成零张量<br>{{s.run[1]===3?'得到 0':'未调用'}}</div>
  </div>
  <div class="result" aria-live="polite">交付{{s.new.length?'图 '+s.new.join('、'):'次数为 0'}}，执行图 {{s.run.join(' → ')}}。<br>返回 [{{s.outputs.join(', ')}}]，前两项直接来自图 1。</div>
 </div>
 <figcaption>三次独立调用共用编译缓存，输入计数依次指定为 5、6、7。第三次不代表已经停止的请求又继续生成。</figcaption>
</figure>
</template>
