<script setup>
import {ref,computed} from 'vue'
const i=ref(1), j=ref(2), cols=ref(3)
const read=computed(()=>[Math.floor(j.value/4)%4, Math.floor(i.value/4)+8*(j.value%4)])
const write=computed(()=>[Math.floor(i.value/4)%4, Math.floor(j.value/4)+8*(i.value%4)])
const sent=computed(()=>read.value[0]!==write.value[0]?'跨 warp':read.value[1]!==write.value[1]?'同一 warp 内不同 lane':'同一线程')
</script>

<template>
  <section class="bench device-plot domain study" aria-label="逻辑下标、内存位置与分布式张量的读写线程">
    <div class="bar"><b>转置读</b><button v-for="[a,b] in [[1,2],[0,4],[0,16]]" :key="a+'-'+b" :aria-pressed="i===a&&j===b" @click="i=a;j=b;cols=b+1">({{a}}, {{b}})</button></div>
    <div class="line"><label>行 i = {{i}}<input type="range" min="0" max="31" v-model.number="i"></label></div>
    <div class="line"><label>列 j = {{j}}<input type="range" min="0" max="31" v-model.number="j"></label></div>
    <div class="line"><label>有效列 {{cols}}<input type="range" min="0" max="32" v-model.number="cols"></label></div>
    <div class="stack">
     <div v-for="([warp,lane],n) in [read,write]" :key="n">
      <div class="band"><b>{{n?'写出':'读入'}} · warp {{warp}} / lane {{lane}}</b><span>{{n?'dst['+(32*i+j)+']':j<cols?'src['+(32*j+i)+']':'掩码关，取 0'}}</span></div>
      <div class="lanes" aria-hidden="true"><span v-for="a in 128" :key="a" :class="{hot:a-1===warp*32+lane}"></span></div>
     </div>
    </div>
    <small>从上到下为四个 warp，每行从左到右为 lane 0 到 31。</small>
    <div class="result" aria-live="polite"><b>{{sent}}。</b>逻辑值由 {{j<cols?'源下标 '+(32*j+i):'备用值 0'}} 决定。切换掩码不会改变布局。</div>
  </section>
</template>

<style scoped>
@import './study.css';
.lanes {display:grid;grid-template-columns:repeat(32,1fr);gap:2px;margin:.42rem 0 0}
.lanes span {background:var(--vp-c-default-soft);border-radius:2px;height:.64rem}
.lanes .hot {background:var(--tone);outline:1px solid var(--tone)}
</style>
