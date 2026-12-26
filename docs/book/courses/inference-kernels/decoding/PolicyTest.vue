<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
import first from '../../../../../examples/inference-kernels/attention/results/test.json'
import again from '../../../../../examples/inference-kernels/attention/results/repeat.json'
import ordinary from '../../../../../examples/inference-kernels/attention/results/cost.json'
const mode=ref(0)
const med=t=>[...t].sort((a,b)=>a-b)[(t.length-1)/2]
const items=computed(()=>first.cases.map((c,i)=>{
 const data=mode.value===0?c.fresh:again.cases[i].us
 const times=ordinary.cases[i].median
 const base=mode.value<2?med(data[c.baseline]):times.library_rule
 const actual=mode.value<2?med(data[c.pick]):mode.value===2?times.cached:times.online
 return {label:c.b+' × '+c.n,delta:100*(actual/base-1),base,actual}
}))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">换一个测量边界，收益还在吗</div>
<div class="options"><button v-for="(v,i) of ['图内复测','另一进程','普通调用查表','普通调用现算']" @click="mode=i" :aria-pressed="mode===i">{{v}}</button></div>
<div v-for="row in items" class="pair"><div class="line"><b>{{row.label}}</b><span class="label">{{row.base.toFixed(1)}} → {{row.actual.toFixed(1)}} µs</span></div>
<div class="line"><div class="scale"><i :style="{left:50+Math.min(0,row.delta/4)+'%',width:Math.abs(row.delta/4)+'%',background:row.delta>0?'var(--amber)':'var(--ac)'}"></i></div>
<b>{{row.delta>0?'+':''}}{{row.delta.toFixed(1)}}%</b></div></div>
<div class="answer" aria-live="polite">相对同一测量方式下的规则选择，{{items.filter(d=>d.delta>0).length}} 组中位数增加。{{mode<2?'段数相同的候选只测一次。':'即使段数相同，选择代码和采样也可能不同。'}}</div>
</div><figcaption>左侧为缩短，右侧为延长，整条范围为 ±200%。前两组只对比固定方案，后两组还包括主机选择与提交。</figcaption></figure>
</template>
<style scoped>.scale{position:relative;background:var(--vp-c-bg-soft);flex:1;height:12px}.scale:after{content:'';position:absolute;left:50%;height:100%;border-left:1px solid var(--hint)}.scale i{position:absolute;height:100%}.pair .line{margin:1px 0;font-size:13px}.pair{margin:10px 0}</style>
