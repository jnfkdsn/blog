<script setup>
import { ref,computed } from 'vue'
import Diagram from '../planning/Diagram.vue'
const offset=ref(0),stride=ref(64)
const samples=computed(()=>{
  let a=0,b=0
  for(let i=offset.value;i<6400;i+=stride.value) i%64===63?b++:a++
  return {a,b}
})
</script>
<template>
  <Diagram title="同一张目标表重复一百次，采样会看到什么">
    <div class="sub">横向排列一条请求的 64 项，最后一个方格是 B。深色标记前四条请求中的样本。</div>
    <div class="switches">
      <button v-for="s in [64,65]" :key="s" :aria-pressed="stride===s" @click="stride=s">间隔 {{s}} 次</button>
      <button @click="offset=63">从 B 开始</button>
    </div>
    <label>起始下标 {{offset}} <input type="range" v-model.number="offset" min="0" max="63"></label>
    <div aria-hidden="true">
      <div class="ticks" v-for="r in 4" :key="r">
        <span v-for="c in 64" :key="c" :class="{tick:(64*(r-1)+c-1-offset)%stride===0}"></span>
      </div>
    </div>
    <div class="row"><strong>实际次数</strong><span>A 6300，B 100</span></div>
    <div class="note" aria-live="polite">整批采到 A {{samples.a}} 次，B {{samples.b}} 次。{{stride===64?'每次都落在同一下标。':'下标随采样移动，仍不能保证每次都估准。'}}</div>
  </Diagram>
</template>
<style scoped>
.ticks { display:grid; grid-template-columns:repeat(64,1fr);gap:1px;margin-block:4px; }
.ticks span { height:14px;background:var(--art-line);border-radius:2px; }
.ticks span:last-child { background:var(--vp-c-warning-soft); outline:1px solid var(--vp-c-warning-1); }
.ticks span.tick { background:var(--art-accent); }
</style>
