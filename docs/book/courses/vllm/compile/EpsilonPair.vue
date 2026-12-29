<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0)
const sample=computed(()=>[[1,1],[1,10],[2,2]][i.value])
const calc=e=>(1/Math.sqrt(1+e)).toFixed(5)
const reason=['常数相同，且有对应模式。','两个头需要不同的除数，共用一个 ε 会改变算法。','一个 ε 就足够，但本版没有注册该常数。']
</script>

<template>
<figure class="ve vc" data-demo="EpsilonPair">
<div class="controls"><button v-for="(s,j) in ['相同且已注册','改 K 的 ε','同改为 2e−6']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="grid" aria-live="polite"><div v-for="(v,j) in sample" :key="j" class="lane">
{{j?'K':'Q'}}　ε = {{v}} × 10⁻⁶<span class="metric">{{calc(v)}}</span><div class="stack"><span class="solid" :style="{flex:calc(v)}"/><span :style="{flex:1-calc(v)}"/></div></div></div>
<div class="lane" :class="i?'warn':'safe'"><strong>实测匹配 {{i?0:1}} 次</strong>　{{reason[i]}}</div>
<figcaption>蓝条为等值向量的数学结果，满格为 1。匹配次数来自另一组随机输入的独立子图实验。</figcaption>
</figure>
</template>
