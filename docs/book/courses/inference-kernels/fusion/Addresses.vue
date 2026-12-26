<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
import report from '../../../../../examples/inference-kernels/projection/results/history.json'
const a=report.comparison,i=ref(8),head=ref(2)
const p=computed(()=>a.positions[i.value]),slot=computed(()=>a.slots[i.value])
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">同一行的三个坐标 <span class="label">每页 8 格，键头宽 128</span></div>
<label class="line">批内行 {{i}}<input type="range" v-model.number="i" min="0" max="17"></label>
<div class="options"><button v-for="n of [0,7,8,15,16,17]" :aria-pressed="i===n" @click="i=n">行 {{n}}</button></div>
<div class="metrics"><span>输入行<b>{{i}}</b></span><span>旋转位置<b>{{p}}</b></span><span>物理槽<b>{{slot}}</b></span></div>
<div v-for="page of [0,1,2,3]" class="page"><b>页 {{page}}</b><span v-for="j in 8" :class="{focus:slot===page*8+j-1,hole:!a.slots.includes(page*8+j-1)}">{{a.slots.includes(page*8+j-1)?a.positions[a.slots.indexOf(page*8+j-1)]:'·'}}</span></div>
<label class="line">KV 头 {{head}}<input type="range" v-model.number="head" min="0" max="7"></label>
<div class="answer" aria-live="polite">通道 5 在 K 输入视图中的偏移为 {{4096*i+128*head+5}}。用位置 {{p}} 的系数旋转，写入键池偏移 {{1024*slot+128*head+5}}。两种偏移均按元素数算。</div>
</div><figcaption>格内是逻辑位置，按物理顺序排放。高亮格接收当前行，圆点是应保留原值的槽。</figcaption></figure>
</template>
<style scoped>
.ker .metrics{grid-template-columns:repeat(3,1fr)}.page{display:grid;grid-template-columns:44px repeat(8,1fr);gap:3px;font-size:13px;line-height:28px;margin:4px 0}
.page span{text-align:center;border-radius:5px;background:var(--tile)}.page .focus{background:var(--ac);color:var(--vp-c-bg);font-weight:bold}.page .hole{background:var(--vp-c-bg-soft)}
</style>
