<script setup>
import {computed, ref} from 'vue'
const at=ref(230), flush=ref(true)
const parts=computed(()=>[
  {name:'等当前窗口结束',n:1000-at.value},
  {name:'决定并传达停止',n:120},
  {name:'已交设备',n:40},
  {name:'应用层继续播放',n:flush.value?0:360}
])
const delay=computed(()=>parts.value.reduce((s,p)=>s+p.n,0))
</script>

<template>
  <figure class="play">
    <label>用户在窗口开始后 <b>{{at}} 毫秒</b>改口
      <input type="range" aria-label="改口时间" min="0" max="990" step="10" v-model.number="at">
    </label>
    <div class="toggle">
      <button v-for="(s,i) in ['清空应用队列','播完应用队列']" :key="s" :aria-pressed="flush===(i===0)" @click="flush=i===0">{{s}}</button>
    </div>
    <div class="lane" aria-hidden="true">
      <div v-for="(p,i) in parts" :key="p.name" :class="'part p'+i" :style="{width:p.n/15.2+'%'}"></div>
    </div>
    <div class="key">
      <div v-for="(p,i) in parts" :key="p.name"><i :class="'p'+i"></i>{{p.name}}　{{p.n}} ms</div>
    </div>
    <div class="read" aria-live="polite">改口后还要等 <b>{{delay}} 毫秒</b>，旧声音才停止。</div>
    <figcaption>各段从改口时刻开始累计，整条刻度为 1,520 毫秒。只移动改口时刻时，假定作出决定时的队列长度不变。这里没有计入新回答的准备时间。</figcaption>
  </figure>
</template>
<style scoped>
.play {margin:1.4rem 0;border-radius:12px;border:1px solid var(--vp-c-divider);padding:clamp(10px,2vw,20px);font-size:.9rem;line-height:1.7}
.play input{display:block;accent-color:#1b8781;width:100%;margin:10px 0}
.toggle,.lane{display:flex;gap:.4rem;flex-wrap:wrap}
.toggle button{background:var(--vp-c-bg-soft);flex:1 0 116px;border:1px solid var(--vp-c-divider);padding:6px 1px;border-radius:7px}
.toggle button[aria-pressed=true]{color:white;background:#126a68}
.play :focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:3px}
.lane{gap:0;border-radius:5px;overflow:hidden;background:var(--vp-c-bg-soft);flex-wrap:nowrap;height:1.6rem;margin:1.2em 0 .7em}
.key{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));font-size:.87rem;font-variant-numeric:tabular-nums}
.key i{display:inline-block;width:11px;height:11px;margin-right:.5rem;border-radius:2px}
.p0{background:#3982af}.p1{background:#188473}.p2{background:#de9643}.p3{background:#ba5873}
.read{margin:.9em 0}
.play figcaption{font-size:.84rem;color:var(--vp-c-text-2)}
</style>
