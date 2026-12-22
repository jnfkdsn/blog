<script setup>
import {ref,computed} from 'vue'
import main from '../../../../../examples/inference-systems/results/recovery/anchors.json'
import './trace.css'
import gpu from '../../../../../examples/inference-systems/results/recovery/gpu/anchors.json'
const useGPU=ref(false)
const n=ref(408), question=ref(5), len=ref(4)
const cases=computed(()=>(useGPU.value?gpu:main).result.filter(x=>x.rows===n.value))
const item=computed(()=>cases.value[question.value])
const trial=computed(()=>item.value.trials.find(t=>t.length===len.value))
const reference=computed(()=>item.value.trials.at(-1))
const fmt=x=>(x*100).toFixed(2)+'%'
const switchRows=k=>{n.value=k;len.value=4}
const bars=computed(()=>[
  ['矩阵相对误差',trial.value.matrix_relative],
  ['提问后的 TV',trial.value.tv],
  ['输入正确答案后的 TV',trial.value.forced_tv]
])
</script>
<template>
<figure class="restore-fig anchor">
  <strong>保留完整 KV，只重建递推层</strong>
  <div class="opts" role="group" aria-label="模型与设备">
    <button :aria-pressed="!useGPU" @click="useGPU=false">0.8B · CPU</button>
    <button :aria-pressed="useGPU" @click="useGPU=true">2B · GPU</button>
  </div>
  <div class="opts" role="group" aria-label="原始前缀长度">前缀
    <button v-for="k in [88,408]" :key="k" :aria-pressed="n===k" @click="switchRows(k)">{{k}} 项</button>
  </div>
  <div class="opts" role="group" aria-label="选择问题">题目
    <button v-for="k in 8" :key="k" :aria-pressed="k===question+1" @click="question=k-1">{{k}}</button>
  </div>
  甲住在{{item.cities[0]}}。乙住在{{item.cities[1]}}。……根据最开头的记录，{{item.question}}住在
  <div class="opts" role="group" aria-label="重放行数">每组重放
    <button v-for="t in item.trials" :key="t.length" :aria-pressed="len===t.length" @click="len=t.length">{{t.length}}</button>
  </div>
  <div v-for="[label,value] in bars" :key="label" class="metric">
    <div>{{label}} <b>{{fmt(value)}}</b></div>
    <div class="track"><span :style="{width:Math.min(100,100*value)+'%'}"></span></div>
  </div>
  <div class="note" aria-live="polite">原始预测“{{reference.greedy}}”，本次“{{trial.greedy}}”。答案是{{item.target}}。<br>本次使用 {{trial.bytes/1024}} KiB 入口表示。</div>
  <figcaption>{{useGPU?'Qwen3.5-2B，GPU':'Qwen3.5-0.8B，CPU'}} 记录。矩阵误差比较提问前的状态，后两项比较两次固定输入后的预测分布。全长重放的三项差异均为零。</figcaption>
</figure>
</template>
<style scoped>
.metric{margin-top:.65rem}
.metric b{float:right;color:var(--sea)}
.track{height:.6rem;border-radius:4px;background:var(--vp-c-divider);margin-top:.22rem;clear:both}
.track span{display:block;height:100%;background:var(--sea);border-radius:inherit}
</style>
