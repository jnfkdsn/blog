<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
import data from '../../../../../examples/inference-kernels/projection/results/choices.json'
const pos=ref(1),r=computed(()=>data.runs[pos.value])
function visit(g,n){
 const a=Math.min(Math.ceil(r.value.m/32),g)
 return [n%a,Math.floor(n/a)]
}
function values(g){return [...r.value.samples_us['g'+g]].sort((a,b)=>a-b)}
const max=computed(()=>Math.max(...values(1),...values(8)))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">同一形状，两种程序编号 <span class="label">输出块 32 × 64</span></div>
<div class="options"><button v-for="(a,i) in data.runs" @click="pos=i" :aria-pressed="pos===i">M = {{a.m}}</button></div>
<div class="sample" v-for="g of [1,8]">
<div class="line"><b>G = {{g}}</b><span>中位数 {{values(g)[4].toFixed(2)}} μs</span></div>
<div class="order"><div v-for="j in 8" :class="'v'+visit(g,j-1)[1]%3">{{visit(g,j-1).join(',')}}</div></div>
<div class="track"><i v-for="(n,i) of values(g)" :style="{left:'calc('+100*n/max+'% + '+(4-8*n/max)+'px)',top:(i%3)*7+'px'}" :class="{mid:i===4}"></i></div>
<div class="line label"><span>0</span><span>{{max.toFixed(1)}} μs</span></div>
</div>
<div class="answer" aria-live="polite">{{Math.ceil(r.m/32)}} 个行块。{{r.m<=32?'两种程序的块顺序一致，不能用调换访问次序来解释计时差。':'G = 8 让相邻编号先访问同一列权重。仅从计时还推不出缓存命中率。'}}</div>
</div><figcaption>显示网格前八个编号的行块、列块，颜色按列块循环。点为每轮 40 次调用的平均值，纵向错开便于辨认，中位数用橙色标出。</figcaption></figure>
</template>
<style scoped>
.order{display:grid;grid-template-columns:repeat(8,1fr);gap:3px}
.order div{text-align:center;border-radius:5px;font-size:12px;padding:6px 0}
.v0{background:var(--tile)}.v1{background:var(--vp-c-warning-soft)}.v2{background:var(--vp-c-danger-soft)}
.track{position:relative;border-bottom:1px solid var(--edge);height:27px;margin:9px 6px 0}
.track i{width:8px;height:8px;background:var(--ac);margin-left:-4px;border-radius:100%;position:absolute}.track .mid{background:#e59c38;outline:2px solid var(--vp-c-bg);z-index:1}
.sample+.sample{margin-top:15px}
</style>
