<script setup>
import {ref,computed} from 'vue'
import Panel from './StorageFigure.vue'
const focus=ref(6)
const levels = [8,4,2,1]
const mask = [1,0,1,1,0,0,1,0]
const sums = (l,r) => mask.slice(l,r).reduce((a,b)=>a+b,0)
const start = (i,h) => Math.floor(i/h)*h
const pieces = computed(() => levels.slice(1).filter(h=>Math.floor(focus.value/h)%2)
  .map(h=>{const r=start(focus.value,h);return '['+(r-h)+','+r+') 有 '+sums(r-h,r)+' 项'}))
</script>

<template>
  <Panel>
    <strong>同一段输入的总数与起点</strong>
    <div class="controls track" role="group" aria-label="沿树追踪某个输入">追踪输入
      <button v-for="i in 7" :key="i" :aria-pressed="i-1===focus" @click="focus=i-1">{{i-1}}</button>
    </div>
    <div class="legend">每格上行是段内总数，下行是段前总数。高亮从根到叶的路径。</div>
    <div class="tree-row" v-for="h in levels" :key="h">
      <span v-for="j in 8/h" :key="j" :class="{selected:start(focus,h)===(j-1)*h}">
        <small v-if="h>1">[{{(j-1)*h}},{{j*h}})</small>
        <small v-else>{{j===8?'补位':j-1}}</small>
        <b>↑{{sums((j-1)*h,j*h)}}</b><b>↓{{sums(0,(j-1)*h)}}</b>
      </span>
    </div>
    <div class="note" aria-live="polite">
      {{pieces.length?pieces.join('，'):'左侧为空'}}。前缀为 {{sums(0,focus)}}。
      {{mask[focus]?'本项写到位置 '+sums(0,focus)+'。':'标记为 0，本项不写。'}}
    </div>
  </Panel>
</template>
<style scoped>
.storage-plot .track{display:grid;grid-template-columns:4.2em repeat(7,minmax(0,1fr));gap:3px}
.storage-plot .track button{padding:6px 0}
.tree-row{display:flex;gap:3px;margin:5px 0}
.tree-row span{flex:1;min-width:0;display:grid;justify-items:center;background:var(--paper);line-height:1.42;padding:4px 0;border:1px solid transparent;border-radius:5px}
.tree-row span.selected{border-color:currentColor;background:var(--soft)}
.tree-row small{font-size:11px}
.tree-row b{font-weight:550}
.tree-row b:last-child{color:var(--accent)}
</style>
