<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const layer=ref(7)
const group=computed(()=>layer.value%4)
const slot=computed(()=>Math.floor(layer.value/4))
const page=computed(()=>[6,7,8,5][group.value])
const offset=computed(()=>((slot.value*35+page.value)*1179648).toLocaleString('en-US'))
</script>

<template>
<figure class="ve hy" data-demo="Grouping">
<div class="hy-row"><strong>A 的 768 项前缀</strong><span class="dim">点选任意层号</span></div>
<div v-for="g in [0,1,2,3]" :key="g">
<div class="hy-row"><span>{{g===3?'全注意力':'递推'}} · 组 {{g}}</span><span>块 {{[6,7,8,5][g]}}</span></div>
<div class="hy-grid" style="--count:6"><button v-for="j in [0,1,2,3,4,5]" :key="j" :class="{'hy-ok':j===slot,'hy-active':j*4+g===layer}" :aria-pressed="j*4+g===layer" @click="layer=j*4+g">层 {{j*4+g}}</button></div>
</div>
<div class="hy-note" aria-live="polite"><strong>层 {{layer}} → 槽 {{slot}} → 块 {{page}}</strong><br/>页首距缓冲区起点 {{offset}} 字节。{{group===3?'该页的前 192 行可用，另有块 4 保存前 576 行。':'该页同时含有短卷积历史与递推矩阵。'}}</div>
<figcaption>横向为六个层槽。同一列共用层槽，每个组占用不同的块号。递推组展示的是 A 另存的快照。</figcaption>
</figure>
</template>
