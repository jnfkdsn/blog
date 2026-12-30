<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const budget=ref(800)
const levels=[['参数',515.078],['就绪',636.975],['开始填充',836.949],['装载期高点',838.449]]
const reason=computed(()=>budget.value<636.975?'连就绪分配也容不下。':budget.value<836.949?'就绪能容纳，开始填充时已超出。':budget.value<838.449?'起点能容纳，装载期仍超出。':'已量到的阶段都在预算内，尚不能保证整机可用。')
</script>

<template>
<figure class="ve vc gen ext" data-demo="Footprint">
<div class="controls"><button v-for="v in [600,800,837,900]" :key="v" :aria-pressed="budget===v" @click="budget=v">{{v}} MiB</button></div>
<b>Marlin · 对照同一个分配上限</b>
<div v-for="[label,value] in levels" :key="label" class="pad">
{{label}} {{value.toFixed(2)}} MiB
<div style="position:relative;height:12px;background:var(--panel)">
<span class="bar" :class="value>budget?'bad':'good'" :style="{width:value/9.5+'%'}"></span>
<i :style="{left:budget/9.5+'%'}" style="position:absolute;top:-3px;height:18px;border-left:2px solid var(--ink)"></i>
</div></div>
<div class="detail" aria-live="polite">{{reason}}</div>
<figcaption>竖线表示假定的上限。四条横条是不同口径或时刻的读数，不可相加。</figcaption>
</figure>
</template>
