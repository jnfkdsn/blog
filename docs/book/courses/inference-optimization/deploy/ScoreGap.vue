<script setup>
import { ref } from "vue"
import "./plots.css"
const round=ref(false)
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">从两列分数推到下一轮分布</div>
    <div class="controls"><button v-for="(v,i) in ['保留 FP32','舍入至 BF16']" :key="v" :aria-pressed="round===!!i" @click="round=!!i">{{v}}</button></div>
    <div class="pair"><div :class="{lit:round}">第 323 列<br><b>10.000</b><br>编号 323</div><div :class="{lit:!round}">第 1021 列<br><b>{{round?'10.000':'10.010'}}</b><br>编号 6602</div></div>
    <div class="stepbar"><span>{{round?'并列取较小列号':'右列领先'}}</span><span class="yes">送入 A 的编号 {{round?323:6602}}</span></div>
    <div class="result" aria-live="polite">下一轮未加限制的最高分编号为 A 的 {{round?6602:11}} 和 C 的 882。</div>
  </div>
  <figcaption>分数来自人为调节偏置的两列，取三位小数。下游结果来自把选出的编号送入原模型后的另一次实测。</figcaption>
</figure>
</template>
