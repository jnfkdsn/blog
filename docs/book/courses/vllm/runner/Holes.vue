<script setup>
import '../schedule/schedule.css'
import {ref} from 'vue'
const step=ref(1)
const old=[['A','B','C'],['—','B','C'],['C','B','—']]
const slots=[['—','C','B','A'],['—','C','B','—'],['—','C','B','—']]
</script>

<template>
<figure class="ve" data-demo="Holes">
<div class="controls"><button v-for="(name,i) in ['初始状态','A 离开','准备下一批']" :key="name" :aria-pressed="step===i" @click="step=i">{{name}}</button></div>
<div aria-live="polite">
<div class="box"><b>v0.11.2 · 持久批次</b><div class="tiles" style="grid-template-columns:repeat(3,1fr)"><span v-for="(q,i) in old[step]" :key="i" :class="{chosen:q==='C',used:q==='C'}">行 {{i}}　{{q}}</span></div>{{step===2?'压实后 C 在第 0 行。':'C 在第 2 行。'}}</div>
<div class="box space"><b>v0.36.0 · 持久请求槽</b><div class="tiles" style="grid-template-columns:repeat(4,1fr)"><span v-for="(q,i) in slots[step]" :key="i" :class="{chosen:q==='C',used:q==='C'}">{{i}}　{{q}}</span></div>{{step===2?'若本轮按 B、C 计算，索引为 [2,1]。':'C 留在槽 1。'}}</div>
</div>
<figcaption>假设没有新请求加入。上方只演示填补空位，下方给出一种可能的执行次序。边框标出同一条 C。</figcaption>
</figure>
</template>
