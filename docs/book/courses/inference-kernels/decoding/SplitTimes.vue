<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
import rec from '../../../../../examples/inference-kernels/attention/results/fixed.json'
const sel=ref(5), pass=ref('us')
const rows=computed(()=>Object.entries(rec.case[pass.value]).filter(([k])=>k!=='torch').map(([s,t])=>{
 const sorted=[...t].sort((a,b)=>a-b)
 return {s:+s,u:sorted[(t.length-1)/2],t}
}))
const now=computed(()=>rows.value.find(d=>d.s===sel.value))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">七条请求的完整调用时间<span class="label">每一行是一个候选</span></div>
<div class="options"><button v-for="(name,k) in {us:'图内搜索',fresh:'图内复测',eager:'普通提交'}" :aria-pressed="pass===k" @click="pass=k;sel=5">{{name}}</button></div>
<button class="bar" v-for="o of rows" @click="sel=o.s" :aria-pressed="sel===o.s"><b>{{o.s}} 段</b><div class="strip"><i :style="{width:100*o.u/120+'%'}"></i></div><span>{{o.u.toFixed(2)}} µs</span></button>
<div class="answer" aria-live="polite">{{sel}} 段，{{35*sel}} 个主块，{{rec.case.workspace[sel]}} B 暂存。样本范围 {{Math.min(...now.t).toFixed(2)}}–{{Math.max(...now.t).toFixed(2)}} µs。</div>
</div><figcaption>条长表示样本中位数。点选一行查看波动范围。图内复测只保留直接写回、规则选择和初次搜索胜出的段数。</figcaption></figure>
</template>
<style scoped>.bar{display:grid;grid-template-columns:40px 1fr 76px;align-items:center;gap:5px;padding:3px;width:100%;border-radius:4px;font-size:12px;text-align:right;min-height:29px}.bar b{text-align:left}.bar[aria-pressed=true]{color:var(--ac);background:var(--tile)}.bar .strip{background:var(--edge)}</style>
