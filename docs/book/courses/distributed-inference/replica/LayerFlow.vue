<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const step=ref(1), layer=ref(1)
const rows=computed(()=>step.value===1?27:1)
const size=computed(()=>rows.value*1024*4/1024)
const n=computed(()=>26+step.value)
</script>
<template>
  <figure class="di" data-demo="LayerFlow">
<div class="choose">
 <button v-for="(label,i) in ['第一次预测','第二次预测']" :key="i" :aria-pressed="i+1===step" @click="step=i+1">{{label}}</button>
</div>
<label>第 {{layer}} 层 · 共 28 层<input type="range" min="1" max="28" v-model.number="layer"></label>
<div class="choose"><button v-for="i in [1,2,28]" :key="i" :aria-pressed="i===layer" @click="layer=i">第 {{i}} 层</button></div>
<div class="state shared"><b>相同的输入　{{rows}} × 1024</b><br>{{layer===1?'嵌入求和复制到两侧':'上一层输出复制在两侧'}}</div>
<div class="tracks">
 <div v-for="r in [0,1]" :key="r"><b>秩 {{r}}</b><br>Q {{8*r}}–{{8*r+7}}<br>KV {{4*r}}–{{4*r+3}}<br><span>历史 {{n}} 个位置</span><br>输出投影的局部贡献</div>
</div>
<div class="state active shared">第 {{2*layer}} 次求和　每侧 {{size}} KiB<br>加一次残差，再分别做归一化</div>
<div class="tracks">
 <div v-for="r in [0,1]" :key="r">通道 {{r*1536}}–{{r*1536+1535}}<br>门控与上投影<br>下投影的局部贡献</div>
</div>
<div class="state active shared">第 {{2*layer+1}} 次求和　每侧 {{size}} KiB<br>加一次残差，恢复 {{rows}} 行</div>
<div class="readout" aria-live="polite">{{layer===28?'最后一行参与词表竞争，选出 '+(step===1?576:3538)+'。':'下一层拿到完整的 '+rows+' 行输入，沿用该层自己的旧历史。'}} 第 {{layer}} 层的键和值留在原进程。</div>
<figcaption>每次前向从嵌入开始计数。跨两列表示两侧数值相同，内存仍各自独立。KiB 只算每人提交给一次求和的张量。</figcaption>
  </figure>
</template>
<style scoped>
.shared{text-align:center}.tracks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;text-align:center;font-size:14px}
.tracks>div{padding:7px 0}
.tracks>div::before,.tracks>div::after{display:block;content:'↓';line-height:1.35;color:var(--accent)}
.tracks>div>span{color:var(--accent)}
@container (max-width:340px){.tracks{font-size:13px;gap:4px}}
</style>
