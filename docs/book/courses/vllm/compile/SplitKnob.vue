<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(2)
const m=computed(()=>i.value===2?57:29)
const shape=computed(()=>i.value===2?['投影与归一化','旋转','整理头与输出','更新和注意力','后续计算']:['投影、归一化、旋转、整理头与输出','更新和注意力','后续计算'])
</script>

<template>
<figure class="ve vc" data-demo="SplitKnob">
<div class="controls"><button v-for="(s,j) in ['原始设置','仅加通用名','加完整重载名']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="dim code">{{['默认切分表','+ vllm_ir::rotary_embedding','+ vllm_ir::rotary_embedding.maybe_inplace'][i]}}</div>
<div class="flow" aria-live="polite">
 <div :class="k%2?'lane safe':'lane'" v-for="(item,k) in shape" :key="item">{{k}}　{{item}}<strong class="dim">　{{k%2?'独立处理':'编译'}}</strong></div>
</div>
<div class="grid"><div class="box">全图分段<span class="metric">{{2*m-1}}</span></div><div class="box">首批重放<span class="metric">{{m}} 次</span></div><div class="box">启动时捕获<span class="metric">{{m}} × 9 + 3 = {{m*9+3}}</span></div></div>
<figcaption>上图只展开首层附近的调用。下方按整个 28 层主干计数，三次构建各用独立目录。</figcaption>
</figure>
</template>
