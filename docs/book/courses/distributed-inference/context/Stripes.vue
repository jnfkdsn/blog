<script setup>
import "./context.css"
import { ref, computed } from "vue"
const width=ref(0),len=ref(0)
const g=computed(()=>1<<width.value)
const n=computed(()=>27+len.value)
const rank=t=>Math.floor(t/g.value)%2
const used=computed(()=>Array.from({length:n.value},(_,j)=>rank(j)).reduce((a,r)=>{a[r]++;return a},[0,0]))
</script>

<template>
  <figure class="di cp" data-demo="Stripes">
    <div class="choose"><button v-for="(s,i) in ['每次 1 项','每次 2 项','每次 4 项']" :key="s" :aria-pressed="i===width" @click="width=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['已有 27 项','已有 28 项','已有 29 项']" :key="s" :aria-pressed="i===len" @click="len=i">{{s}}</button></div>
    <div class="legend">格内是全局位置。颜色和下方进程号表示所有者，框出待追加项。</div>
    <div class="matrix" style="grid-template-columns:repeat(8,1fr)">
    <span v-for="t in 32" :key="t" :class="[t>n+1?'mute':rank(t-1)?'orange':'blue',{picked:t===n+1}]">{{t-1}}<b>{{t>n+1?'·':'P'+rank(t-1)}}</b></span>
    </div>
    <div class="readout" aria-live="polite">已存 {{used.join(' / ')}} 项。追加 {{n}} 时进程 {{rank(n)}} 写本地序号 {{used[rank(n)]}}。</div>
    <figcaption>一次为一个进程分配 g 个连续位置。两侧分别从本地序号 0 写起。</figcaption>
  </figure>
</template>
