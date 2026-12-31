<script setup>
import "./context.css"
import { ref, computed } from "vue"
import run from "../../../../../examples/distributed-inference/context/results/qwen.json"
const idx=ref(1)
const step=computed(()=>run.steps[idx.value])
const loc=computed(()=>run.writes.find(row=>row[0]===step.value.length-1))
</script>

<template>
  <figure class="di cp" data-demo="ReadBack">
    <div class="choose"><button v-for="(s,i) in ['迁移前','输入 576','输入 3538','输入 702']" :key="s" :aria-pressed="i===idx" @click="idx=i">{{s}}</button></div>
    <div v-if="loc" class="path"><span>位置 {{loc[0]}}</span>→<span>秩 {{loc[1]}}</span>→<span>页 {{loc[2]}} 偏移 {{loc[3]}}</span></div>
    <div class="pair"><div>正常迁移与原布局<br>TV {{step.same_prefix.toExponential(2)}}<br>首选 {{step.greedy[2]}}</div><div>重复旧项与正常迁移<br>TV <b :class="{hot:idx}">{{step.fault.toFixed(6)}}</b><br>首选 {{step.greedy[3]}}</div></div>
    <div class="readout" aria-live="polite">{{step.first?'首处残差差异为 '+step.first+'。第 0 层当步新增 KV 仍然相等。':'未读取目标页。当前首选来自预填充。'}}</div>
    <figcaption>两进程 CPU 实际记录，固定后续输入。第一次比较改变布局，第二次比较只改变一份历史内容。</figcaption>
  </figure>
</template>
