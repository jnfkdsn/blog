<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const budget=ref(240)
const n=computed(()=>Math.floor(budget.value/6.75))
const slots=computed(()=>Math.floor(n.value/13))
</script>

<template>
<figure class="ve hy" data-demo="Capacity">
<div class="controls"><button v-for="v in [240,243,264]" :key="v" :aria-pressed="budget===v" @click="budget=v">{{v}} MiB</button></div>
<div aria-live="polite">
<div class="hy-row"><strong>{{n}} 块 · 可用 {{n-1}} 块</strong><span>余 {{(budget-6.75*n).toFixed(2)}} MiB</span></div>
<div class="hy-grid hy-pool"><b v-for="i in n" :key="i" :class="{'hy-ok':i>1,'hy-lost':i===1}">{{i-1}}</b></div>
<div class="hy-row"><strong>每请求规划 13 块</strong><span>递推 3 + 3 + 3，注意力 4</span></div>
<div class="hy-band"><span class="hy-teal" v-for="i in 3" :key="i" style="flex:3"/><span style="flex:4"/></div>
<div class="hy-note">报告按 {{n}} ÷ 13 估计，为 {{(n/13).toFixed(2)}} 倍，折合 {{Math.floor(n/13*2048).toLocaleString('en-US')}} 个位置。{{slots===3?'若每条确实要占 13 块，扣掉空块就凑不齐三条。':'要判断能否接纳下一条，还要看当前请求和各组余量。'}}</div>
</div>
<figcaption>0 号预留。240 MiB 为实测，另两档在同一布局下推算。每条按满长计算，不扣除可能共享的前缀。</figcaption>
</figure>
</template>
