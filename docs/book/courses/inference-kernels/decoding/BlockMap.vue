<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
import all from '../../../../../examples/inference-kernels/attention/results/flex.json'
const which=ref('linear'),selected=ref(8)
const info=computed(()=>all[which.value])
const val=computed(()=>info.value.matrix.flat()[selected.value])
const total=computed(()=>info.value.matrix.flat().filter(v=>v>0).length)
const describe=v=>!v?'跳过':v===16384?'全满':'部分'
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">同一条逻辑窗口落到哪些物理块<span class="label">每格 128 × 128</span></div>
<div class="options"><button v-for="(label,k) in {linear:'顺序 385',scatter:'打散 385',narrow:'打散 129'}" :aria-pressed="which===k" @click="which=k">{{label}}</button></div>
<div class="note">在网格中点选一格。窄屏可横向滑动。</div>
<div class="hscroll"><div class="gridmask"><button v-for="(n,i) of info.matrix.flat()" :aria-label="'行 '+Math.floor(i/33)+' 列 '+i%33+' '+n+' 对'" :aria-pressed="i===selected" @click="selected=i" :class="{solid:n===16384,part:n>0&&n<16384}">{{n===16384?'满':n?'·':''}}</button></div></div>
<div class="line"><span>空白可跳过，点为部分</span><span>{{total}} / 99 非空</span></div>
<div class="metrics"><span>有效对数<b>{{info.pairs}}</b></span><span>非空区域有效率<b>{{(info.pairs/total/16384*100).toFixed(1)}}%</b></span></div>
<label class="line">选格<input type="range" v-model.number="selected" min="0" max="98"></label>
<div class="answer" aria-live="polite">块行 {{Math.floor(selected/33)}}，物理块列 {{selected%33}}。{{describe(val)}}，有 {{val}} 个有效配对。</div>
</div><figcaption>第一块行来自 A，其余两行来自 B。打散页只换存储次序，缩小窗口才会改变逻辑可见性。各格计数从实际输入的逐项掩码独立求和。</figcaption></figure>
</template>
<style scoped>.hscroll{overflow-x:auto;padding:4px}.gridmask{display:grid;grid-template-columns:repeat(33,minmax(0,1fr));gap:2px;min-width:620px}.gridmask button{height:32px;border-radius:2px;background:var(--vp-c-bg-soft);color:var(--text);font-size:12px;font-weight:700}.gridmask .solid{color:var(--ac);background:var(--tile)}.gridmask .part{color:var(--amber);background:var(--warm);font-size:19px}.gridmask [aria-pressed=true]{outline:2px solid var(--ac);outline-offset:0}</style>
