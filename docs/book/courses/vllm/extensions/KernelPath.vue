<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const mode=ref(1), n=ref(255)
const path=computed(()=>[
 ['MarlinLinearKernel','Marlin 设备内核'],
 ['AutoAWQLinearMethod',n.value<256?'四位乘法 → 部分和归约':'还原 8 MiB → FP16 矩阵乘'],
 ['AutoAWQLinearMethod','1024 除以 96 余 64，拒绝创建参数']
][mode.value])
</script>

<template>
<figure class="ve vc gen ext" data-demo="KernelPath">
<div class="controls"><button v-for="(label,i) in ['自动选择','强制普通路径','组长 96']" :key="i" :aria-pressed="i===mode" @click="mode=i">{{label}}</button></div>
<div class="controls"><button v-for="size in [1,32,255,256]" :key="size" :disabled="mode===2" :aria-pressed="mode!==2&&n===size" @click="n=size">{{size}} 行</button></div>
<div class="swatch"><span>输入 1024</span><span>输出 4096</span><span>组长 {{mode===2?96:128}}</span></div>
<div class="detail" aria-live="polite">{{path[0]}}<br><b>{{path[1]}}</b></div>
<figcaption>前两条路径在同一份权重上采集。组长 96 单独测试配置选择与参数创建，未调用矩阵乘。</figcaption>
</figure>
</template>
