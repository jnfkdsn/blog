<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const reversed=ref(false)
const u=ref(60)
const bins=computed(()=>{const a=[{i:0,w:4},{i:1,w:2},{i:3,w:1}], b=[{i:4,w:4},{i:6,w:1}];return reversed.value?[...b,...a]:[...a,...b]})
const token=computed(()=>{let s=0;return bins.value.find(t=>100*(s+=t.w)>u.value*12).i})
</script>
<template>
  <figure class="di" data-demo="MassDraw">
<div class="choose"><button v-for="(s,i) in ['左片在前','右片在前']" :key="s" :aria-pressed="reversed===!!i" @click="reversed=!!i">{{s}}</button></div>
<div class="keys"><span>编号 0–3</span><span>编号 4–7</span></div>
<div class="track" style="height:39px"><span v-for="t in bins" :key="t.i" :class="{other:t.i>=4}" :style="{width:t.w/12*100+'%'}">{{t.i}}</span></div>
<div style="position:relative;height:11px;margin:-14px 0 6px"><b class="pin" :style="{left:u+'%'}"/></div>
<label>均匀数 u = {{(u/100).toFixed(2)}}<input type="range" min="0" max="99" v-model.number="u" aria-label="均匀数的百分位"></label>
<div class="readout" aria-live="polite">坐标 {{(u*12/100).toFixed(2)}} 落在编号 {{token}} 的区间内。</div>
<figcaption>每段宽度与词元概率成正比。交换两片的位置，再拖动随机数。权重为零的词元没有区间。</figcaption>
  </figure>
</template>
<style scoped>
.pin {position:absolute;top:0;transform:translateX(-50%);border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:9px solid var(--vp-c-text-1)}
</style>
