<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const single=ref(true), winner=ref(1)
const heads=computed(()=>single.value?['0…3','4…7']:['0…7','0…7'])
</script>
<template>
  <figure class="di" data-demo="ReplicaMap">
<div class="choose"><button v-for="(t,i) in ['一个副本 · TP2','两个副本 · DP2']" :key="t" :aria-pressed="single===(i===0)" @click="single=i===0">{{t}}</button></div>
<div class="pair">
  <div v-for="i in [0,1]" :key="i" :class="{active:single&&i===winner}">
   <b>进程 {{i}}　请求 {{single||i===0?'A':'B'}}</b><br>
   每层 KV 头 {{heads[i]}}<br>
   词表 {{single?(i?'后半':'前半'):'全部'}}<br>
   {{single?(i===winner?'提供胜出候选':'提供另一候选'):'独立选词'}}
  </div>
</div>
<div v-if="single" class="choose"><button :aria-pressed="winner===1" @click="winner=1-winner">切换胜出候选的来源</button></div>
<div class="readout" aria-live="polite">{{single?'两人都用进程 '+winner+' 提供的编号继续处理 A。由进程 0 发送一次。':'进程 0 发送 A，进程 1 发送 B。两个请求的下一次输入可以不同。'}}</div>
<figcaption>一种静态分工。每份模型有八个键值头。这里不考虑跨副本共享专家或缓存。</figcaption>
  </figure>
</template>
