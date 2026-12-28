<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import tree from '../../../../../examples/inference-optimization/results/inflight/tree.json'
const t=tree.data
const mode=ref(0)
const query=ref(5)
const cols=computed(()=>t.mask[query.value].map((v,i)=>mode.value===1?Number(i<=query.value):v))
const extra=computed(()=>cols.value.flatMap((v,i)=>v&&!t.mask[query.value][i]?[i]:[]))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">为一个查询选择可以读取的树节点</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['按祖先','按行号下三角']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div class="controls"><button v-for="i in 7" :key="i" type="button" @click="query=i-1" :aria-pressed="query===i-1">行 {{i-1}}</button></div>
    <div v-for="(level,i) in [[0],[1,2],[3,4,5,6]]" :key="i" class="level">
     <div v-for="j in level" :key="j" :class="{accent:cols[j],warn:extra.includes(j),query:j===query}">
     {{j}}<br><small>{{t.nodes[j]}}</small></div>
    </div>
    <div class="result" aria-live="polite">查询行 {{query}} · 位置 {{t.pos[query]}} · 存储下标 {{6+query}}<br>可见树内行 {{cols.flatMap((v,i)=>v?[i]:[]).join('、')}}。{{extra.length?'误读 '+extra.join('、'):'没有跨分支读取。'}}</div>
  </div>
  <figcaption>上层每个节点的两个孩子在下一层左右对齐。框内是查询，着色的是可读节点，虚线标出误读。省略全部可见的六个旧位置和隔离的空行。</figcaption>
</figure>
</template>

<style scoped>
.level{display:flex;gap:6px;padding:4px 0}.level>div{flex:1;text-align:center;padding:3px 0;color:var(--quiet);border-radius:5px}.level .accent{background:var(--sel);color:var(--tone)}.level .query{outline:2px solid currentColor}.level .warn{color:var(--alert);outline:1px dashed currentColor}
</style>
