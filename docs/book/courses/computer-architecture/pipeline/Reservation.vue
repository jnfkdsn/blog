<script setup>
import {ref, computed} from 'vue'
import '../circuits/circuit.css'
const modes=[['每拍',[0,1,2,3,4,5]],['每 2 拍',[0,2,4,6]],['每 3 拍',[0,3,6,9]],['交替 1、3',[0,1,4,5,8,9]]]
const mode=ref(0)
const starts=computed(()=>modes[mode.value][1])
const uses=computed(()=>Array.from({length:12},(_,i)=>starts.value.filter(s=>s===i||s+2===i)))
const bad=computed(()=>uses.value.findIndex(x=>x.length>1))
</script>
<template>
<figure class="ckt bookres">
  <div class="bar"><button v-for="(m,i) in modes" :key="m[0]" :aria-pressed="mode===i" @click="mode=i">{{m[0]}}</button></div>
  <div class="small">每行是一笔。按列看同一个加法器，框内数字是第几次使用。</div>
  <div class="grid">
    <span>拍</span><small v-for="(_,t) in uses" :key="t">{{t}}</small>
    <template v-for="s in starts" :key="s">
      <span>{{s}} 起</span>
      <div v-for="(a,t) in uses" :key="t" class="tile" :class="{hot:a.includes(s),conflict:a.length>1&&a.includes(s)}">{{t===s?'1':t===s+2?'2':''}}</div>
    </template>
  </div>
  <div class="answer" aria-live="polite">
    <template v-if="bad!==-1">第 {{bad}} 拍首次冲突。第 {{bad-2}} 拍启动的操作要再加一次，刚启动的操作也要用加法器。</template>
    <template v-else>没有冲突。{{mode===2?'第 1、4、7、10 拍都空着。':'每拍恰好完成一次加法。'}}</template>
  </div>
</figure>
</template>
<style scoped>
.bookres .grid{grid-template-columns:3em repeat(12,minmax(0,1fr));align-items:center;margin-top:9px}
.bookres .tile{height:29px;background:var(--vp-c-bg)}
.bookres .tile.hot{background:var(--tint);font-weight:600}
.bookres .tile.conflict{background:var(--vp-c-warning-soft);border:2px solid var(--vp-c-warning-1);color:var(--vp-c-warning-1)}
@media(max-width:520px){.bookres .grid{font-size:12px;gap:2px}}
</style>
