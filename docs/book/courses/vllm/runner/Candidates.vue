<script setup>
import '../schedule/schedule.css'
import {computed,ref} from 'vue'
const i=ref(0)
const b=computed(()=>[[0,15,0,14],[15,46,1,31],[46,55,1,9],[55,56,1,1]][i.value])
</script>

<template>
<figure class="ve" data-demo="Candidates">
<div class="controls"><button v-for="n in 4" :key="n" :aria-pressed="i===n-1" @click="i=n-1">第 {{n}} 轮</button></div>
<div aria-live="polite">
<div class="subtitle"><b>B · 段末逻辑位置 {{b[1]-1}}</b>原始提示 55 项</div>
<div class="strip"><span class="history" :style="{flex:b[0]}"></span><span class="solid" :style="{flex:b[1]-b[0]}"></span><span :style="{flex:56-b[1]}"></span></div>
<div class="box">取输入行 {{b[3]}} → 预测行 {{b[2]}} → 候选 {{i===3?68:198}}<br/><span :class="i<2?'extra':'label'">{{i<2?'有效数 0 · 后面还有已知输入':'有效数 1 · 计入输出'}}</span></div>
<div class="line">{{['下一轮先读 515。','下一轮先读 546。','下一轮把 198 当作位置 55 的输入。','达到两项输出上限，生成结束。'][i]}}</div>
</div>
<figcaption>绿色为已处理的位置，蓝色为本轮新行。四轮按原提示加首个生成词元的 56 个位置对齐。所有行号从 0 开始。</figcaption>
</figure>
</template>
