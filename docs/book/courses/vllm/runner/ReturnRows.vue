<script setup>
import '../schedule/schedule.css'
import {ref} from 'vue'
const naive=ref(false)
const owner=['B','C','Long']
const ids=[198,882,198], lp=['−0.45153','−0.00008','−2.62238']
</script>

<template>
<figure class="ve" data-demo="ReturnRows">
<div class="controls"><button :aria-pressed="!naive" @click="naive=false">按内部号回查</button><button :aria-pressed="naive" @click="naive=true">按排列直接配对</button></div>
<div class="box">结果行　0 · B　1 · C　2 · Long</div>
<div aria-live="polite">
<div v-for="(name,i) in ['B','Long','C']" :key="i" class="line">
<div class="track"><b>{{name}}</b> 取 {{naive?i:owner.indexOf(name)}} 行 → 编号 {{ids[naive?i:owner.indexOf(name)]}}<span>分数 {{lp[naive?i:owner.indexOf(name)]}}</span></div>
<span v-if="naive&&owner[i]!==name" class="extra">错配 · 这行属于 {{owner[i]}}</span></div>
</div>
<figcaption>按调度顺序列出第三轮结果。正确路径来自真实记录。直接配对只演示一个错误实现，没有改动引擎。</figcaption>
</figure>
</template>
