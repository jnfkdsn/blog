<script setup>
import { ref, computed } from 'vue'
import '../experts/figures.css'
const size = ref(4)
const step = ref(5)
const groups = computed(()=>{
  const out = []
  for(let i=1; i<step.value; i+=size.value) {
    const end = Math.min(step.value,i+size.value)
    out.push({start:i,end,full:end-i===size.value,items:Array.from({length:end-i},(_,j)=>'v'+(i+j))})
  }
  return out
})
</script>

<template>
  <figure class="exp-figure source">
    <strong>子层 {{step}} 的深度注意力</strong>
    <div class="controls">
      <button v-for="v in [1,2,4,8]" :key="v" :aria-pressed="size===v" @click="size=v">块长 {{v}}</button>
    </div>
    <label class="range">接收子层 {{step}} · {{step%2?'注意力':'前馈'}}
      <input type="range" min="1" max="8" v-model.number="step">
    </label>
    <div class="strip">
      <div v-for="i in 8" :key="i" :class="['tile',{on:i===step,near:i<step&&i>step-1-(step-1)%size,edge:(i-1)%size===0}]">
        {{i}}<br>{{i<step?'v'+i:i===step?'读':'·'}}
      </div>
    </div>
    <div class="sources">
      <div class="tile">嵌入<br><b>b0</b></div>
      <div v-for="g in groups" :key="g.start" :class="['tile',{near:!g.full}]">
        {{g.full?'完整块':'部分和'}}<br><b>{{g.items.join(' + ')}}</b>
      </div>
    </div>
    <div class="tile on" aria-live="polite">{{groups.length+1}} 项一起打分与归一化<br>↓<br>子层 {{step}} 读入加权和，产生 v{{step}}</div>
    <figcaption>上排沿深度排列，粗线标出块首。每个来源只占一个分数。{{(step-1)%size===0?'当前块还没有输出，分母中没有它。':'部分和只含本块已经产生的输出。'}}</figcaption>
  </figure>
</template>

<style scoped>
.source>.tile {text-align:center;padding:.5rem}
.source .strip {grid-template-columns:repeat(8,minmax(0,1fr))}
.edge {border-left:3px solid var(--vp-c-text-2)}
.sources {display:flex;gap:.4rem;flex-wrap:wrap;margin:.75rem 0}
.sources .tile {flex:auto;padding:.5rem;text-align:center;min-width:60px}
</style>
