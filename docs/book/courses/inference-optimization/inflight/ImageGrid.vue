<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import mixed from '../../../../../examples/inference-optimization/results/inflight/mixed.json'
const mode=ref(0),row=ref(6)
const item=computed(()=>mixed.vision[mode.value])
const cols=computed(()=>item.value.grid[2]/2)
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一个视觉特征行号对应的三轴位置</div><div class="controls"><button type="button" v-for="(label,i) in ['128 × 192','96 × 256','128 × 256']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <label>视觉行号 {{row}}（从 0 开始）<input type="range" min="0" max="23" v-model.number="row"></label>
    <div class="grid" :style="{gridTemplateColumns:'repeat('+cols+', minmax(0,1fr))'}"><span v-for="(_,i) in item.features[0]" :key="i" :class="{accent:i===row}">{{i}}</span></div>
    <div class="readout"><b>时间、高、宽 ({{item.coords.map(axis=>axis[row]).join(', ')}})</b><span>视觉行 {{item.features[0]}}</span></div>
    <div class="result" aria-live="polite">主干 {{item.submitted}} 行 · 偏移 {{item.delta}} · 下一位置 {{item.next_pos}}</div>
  </div>
  <figcaption>每格是合并后的一行视觉特征。滑块选取三组输入都拥有的前 24 行，切换图像时保留行号。</figcaption>
</figure>
</template>

<style scoped>
.grid{display:grid;gap:4px;font-size:12px;text-align:center}.grid span{background:var(--box);border-radius:4px;padding:6px 0}.grid .accent{background:var(--sel);outline:2px solid var(--tone)}
</style>
