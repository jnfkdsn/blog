<script setup>
import "./context.css"
import { ref, computed } from "vue"
import data from "../../../../../examples/distributed-inference/context/results/device.json"
const i=ref(0)
const x=computed(()=>data.merge[i.value])
</script>

<template>
  <figure class="di cp" data-demo="KernelErrors">
    <div class="choose"><button v-for="(s,j) in ['自然底','底 2','底用错','漏掩码']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="legend">最大分量绝对误差 · 条长按 log₁₀ 分级，从 0.001 起</div>
    <div class="bars"><template v-for="(v,j) in x.max_by_row" :key="j">
    <span>长度 {{[13,1,7][j]}}</span><div class="bar"><i :class="{extra:v>0.03}" :style="{width:(20*(3+Math.log10(v)))+'%'}"></i></div><b>{{v.toFixed(5)}}</b>
    </template></div>
    <div class="readout" aria-live="polite">{{x.pad_zero&&x.pad_neg_inf?'填充正确':'填充错误'}}　LSE 最大误差 {{x.max_lse_error_vs_natural.toExponential(2)}}</div>
    <figcaption>三条有效行与 FP64 直算比较。填充行只查输出和 LSE 哨兵。颜色区分此次对照中误差是否超过 0.03。</figcaption>
  </figure>
</template>
