<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const step=ref(2)
const items=[
 ['缺少 K','模型未启动','缺少 qkv_proj.weight.k，不能比较前向结果。',null],
 ['正确装载','首选 6588','三段切片以及全部 33 处计算结果都相同。',[0,0,0,0,0]],
 ['交换 K、V','首选 220','第一个差异在 K、V 投影，早于注意力。',[0,1.056,2.997,2.172,1.310]]
]
const current=computed(()=>items[step.value])
</script>

<template>
<figure class="ve vc gen ext" data-demo="LayerCheck">
<div class="controls"><button v-for="(d,i) in items" :key="i" :aria-pressed="step===i" @click="step=i">{{d[0]}}</button></div>
<b>对照原生 vLLM · 相对误差</b>
<div v-for="(label,i) in ['Q','K','V','层 0','logits']" :key="i" class="trace">
<b>{{label}}</b><div style="flex:1"><span v-if="current[3]" class="bar bad" :style="{width:100*current[3][i]/3+'%'}"></span></div>
<span>{{current[3]?.[i] ?? '无数据'}}</span></div>
<div class="detail" aria-live="polite"><b>{{current[1]}}</b>　{{current[2]}}</div>
<figcaption>三条路径使用同一个分组文件，只修改第一层恢复逻辑。横条的满刻度为 3。</figcaption>
</figure>
</template>
