<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
import data from '../../../../../examples/inference-optimization/results/partition/cold.json'
const i=ref(1)
const names=data.map(p=>p.tag)
const p=computed(()=>data[i.value])
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">每次调用中，有多少时间在后端入口与返回之间</div>
    <div class="controls"><button type="button" v-for="(label,j) in names" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div>
    <div v-for="(x,j) in p.calls" :key="j" class="meter">
  <div class="readout"><span>第 {{j+1}} 次 · {{x.n}} 行</span><b>{{x.elapsed_ms.toFixed(3)}} ms</b></div>
  <div class="lane"><i :style="{width:100*(x.backend_ms[0]||0)/x.elapsed_ms+'%'}"></i></div>
  <div class="note">{{x.backend_ms.length?('后端 '+x.backend_ms[0].toFixed(3)+' ms · 图缓存'+(x.delta.fxgraph_cache_hit?'命中':'未命中')):'未再次进入后端'}}</div></div>
  <div class="result" aria-live="polite">{{p.tag}}　创建调用对象 {{p.setup_ms.toFixed(2)}} ms，进程总时间 {{p.process_ms.toFixed(2)}} ms。</div>
  </div>
  <figcaption>每行单独归一到该次同步调用的总时间。横条表示后端所占比例，绝对时间见行末。</figcaption>
</figure>
</template>
