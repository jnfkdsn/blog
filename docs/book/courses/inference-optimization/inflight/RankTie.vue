<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import tree from '../../../../../examples/inference-optimization/results/inflight/tree.json'
const mode=ref(2)
const t=tree.data
const u=computed(()=>[.125,.55,.99][mode.value])
const rank=computed(()=>t.law[2].cuts.filter(v=>u.value>=v).length)
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">行 2 的逆累积分布抽样</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['u = 0.125','u = 0.55','u = 0.99']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div class="meter" v-for="(r,i) in [t.law[2],t.single[2]]" :key="i">
     <b>{{i?'独立整句':'树验证'}}</b>
     <div class="scale"><span v-for="(v,j) in r.tokens" :key="v" :class="{hot:j===rank}" :style="{width:100*([ ...r.cuts, 1][j]-[0,...r.cuts][j])+'%'}">{{v}}</span>
     <i :style="{left:u*100+'%'}"></i></div></div>
     <div class="result" aria-live="polite">第 {{rank+1}} 段 · {{rank===2?'同一段质量分给了不同词元。':'两边选中同一个词元。'}}</div>
  </div>
  <figcaption>区间宽度按实际概率绘制，竖线标记同一个随机数。整句的第三名显示本次设备返回的结果。</figcaption>
</figure>
</template>

<style scoped>
.scale{display:flex;position:relative;margin:12px 0}.scale span{font-size:12px;text-align:center;background:var(--box);padding:9px 0;border-right:1px solid var(--rule)}.scale .hot{background:var(--sel);color:var(--tone);font-weight:bold}.scale i{position:absolute;top:-6px;bottom:-6px;border-left:2px dashed var(--alert)}
</style>
