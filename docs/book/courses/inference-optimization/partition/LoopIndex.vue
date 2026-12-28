<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const row=ref(2),col=ref(7)
const index=computed(()=>2048*row.value+col.value)
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">一个输出位置要读取哪些下标</div>
    <label>行 i = {{row}}<input type="range" min="0" max="31" v-model.number="row"></label>
<label>列 j = {{col}}<input type="range" min="0" max="2047" v-model.number="col"></label>
    <div class="canvas"><div class="note">平方和读取的行</div>
<div class="bars"><i v-for="r in 32" :key="r" :class="{active:row===r-1}"></i></div>
<div class="readout"><span>x 和 skip 各读 2048 项</span><b>{{row*2048}} … {{(row+1)*2048-1}}</b></div>
<div class="lane"><i :style="{left:99*col/2047+'%',width:'1%'}"></i></div></div>
<div class="result" aria-live="polite">写 y[{{index}}] 时，使用 x[{{index}}]、skip[{{index}}]、平方和 s[{{row}}] 和增益 g[{{col}}]。</div>
  </div>
  <figcaption>下标按连续存储展平。只移动列，统计量的下标不变。只移动行，增益的下标不变。</figcaption>
</figure>
</template>

<style scoped>
.bars{display:grid;grid-template-columns:repeat(32,1fr);gap:2px}.bars i{height:22px;background:var(--rule)}.bars .active{background:var(--tone)}
</style>
