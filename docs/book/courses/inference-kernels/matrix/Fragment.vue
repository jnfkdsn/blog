<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const lane=ref(13), k=ref(0)
const g=computed(()=>Math.floor(lane.value/4)), col=computed(()=>2*(lane.value%4))
const mat=[['A',16,16],['B',16,8],['D',16,8]]
function owner(n,r,c){
  return n==='B'?c*4+Math.floor(r%8/2):r%8*4+Math.floor(c%8/2)
}
function mark(n,w,i){
 const r=Math.floor(i/w),c=i%w
 return {mine:owner(n,r,c)===lane.value,prod:n==='A'?r===g.value&&c===k.value:n==='B'?r===k.value&&c===col.value:r===g.value&&c===col.value}
}
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">一个 warp 的三份片段 <span class="label">行向下，列向右，从 0 开始</span></div>
<label class="line">lane {{lane}} <input type="range" min="0" max="31" v-model.number="lane"></label>
<div class="options"><button v-for="n in [0,7,13,31]" @click="lane=n" :aria-pressed="lane===n">lane {{n}}</button></div>
<div class="mats"><div v-for="[n,r,w] of mat"><b>{{n}}</b>
<div class="matrix" :style="{gridTemplateColumns:'repeat('+w+',1fr)'}"><i v-for="p in r*w" :class="mark(n,w,p-1)"></i></div></div></div>
<label class="line">乘积序号 k = {{k}} <input type="range" min="0" max="15" v-model.number="k"></label>
<div class="answer" aria-live="polite">lane {{lane}} 累加 D[{{g}}, {{col}}]。第 {{k}} 项用到 lane {{owner('A',g,k)}} 的 A[{{g}}, {{k}}] 和 lane {{owner('B',k,col)}} 的 B[{{k}}, {{col}}]。</div>
</div><figcaption>实心格是所选 lane 持有的全部元素。橙色边框沿它的第一个输出追踪一项乘积。B 按数学坐标显示，物理 W 的两个轴与它相反。</figcaption></figure>
</template>
<style scoped>
.mats{display:grid;grid-template-columns:2fr 1fr 1fr;gap:3%;text-align:center;margin:12px 0}
.matrix{display:grid;gap:1px}
.matrix i{display:block;aspect-ratio:1;border-radius:1px;background:var(--edge)}
.matrix .mine{background:var(--ac)}
.matrix .prod{outline:2px solid #ea932c;outline-offset:-1px;z-index:1}
</style>
