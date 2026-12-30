<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const mode=ref(0)
const patterns=[
 [[0,1,1.5],[1,2,1.5],[2,3,1.5],[3,0,1.5]],
 [[0,2,1.5],[2,1,1.5],[1,3,1.5],[3,0,1.5]],
 [[0,1,1],[1,0,1],[2,3,1],[3,2,1],[0,2,.5],[2,0,.5],[1,3,.5],[3,1,.5]]
]
const edges=computed(()=>patterns[mode.value])
const outside=(a,b)=>(a<2)!==(b<2)
const remote=computed(()=>edges.value.filter(([a,b])=>a<2&&outside(a,b)).reduce((s,e)=>s+e[2],0))
</script>
<template>
  <figure class="di" data-demo="HostReduction">
<div class="choose"><button v-for="(m,i) in ['同机相邻','跨机交替','分层归约']" :key="m" :aria-pressed="mode===i" @click="mode=i">{{m}}</button></div>
<div class="keys"><span>机内</span><span>跨机</span></div>
<div class="pair"><div v-for="h in [0,1]" :key="h"><b>{{h?'右机':'左机'}}发出</b>
<div v-for="([a,b,v],j) in edges.filter(e=>Math.floor(e[0]/2)===h)" :key="j">{{a}} → {{b}}　{{v}} M
<div class="bar"><i :class="{extra:outside(a,b)}" :style="{width:v*100/1.5+'%'}"></i></div></div>
</div></div>
<div class="readout" aria-live="polite">每机向外发 {{remote}} M，四秩共发 6 M。</div>
<figcaption>合并同向边的全部轮次。条长为该方向的载荷，不表示同时发生。</figcaption>
  </figure>
</template>
