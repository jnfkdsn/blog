<script setup>
import "./context.css"
import { ref, computed } from "vue"
const mode=ref(2),win=ref(0)
const length=computed(()=>win.value?3:6)
function source(r,k){return mode.value===0?0:mode.value===1?Math.floor(r/3):k%2}
</script>

<template>
  <figure class="di cp" data-demo="VisibilityMap">
    <div class="choose"><button v-for="(s,i) in ['按头','按查询行','按历史位置']" :key="s" :aria-pressed="i===mode" @click="mode=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['完整因果','窗口 3']" :key="s" :aria-pressed="i===win" @click="win=i">{{s}}</button></div>
    <div class="legend">每行是查询，每列是键。格内为负责该次点积的进程号。</div>
    <div class="matrix" style="grid-template-columns:repeat(7,1fr)">
    <span>t / j</span><span v-for="k in 6" :key="k">k{{k-1}}</span>
    <template v-for="r in 6" :key="'q'+r">
    <span>q{{r-1}}</span>
    <span v-for="k in 6" :key="k" :class="k>r||r-k>=length?'mute':source(r-1,k-1)?'orange':'blue'">{{k>r||r-k>=length?'·':source(r-1,k-1)}}</span>
    </template>
    </div>
    <div class="readout" aria-live="polite">末行看 {{length}} 项。{{mode===0?'图中是头 0，进程 1 同时处理头 1 的整张图。':mode===1?'进程 1 完整计算第 5 行，需要读齐对应键。':win?'两片分别贡献 1 和 2 项，按概率质量归并。':'两片分别贡献 3 和 3 项，按概率质量归并。'}}</div>
    <figcaption>只画一个请求。沿行分工时假设所需的键已送达，沿列分工时假设查询已送达。</figcaption>
  </figure>
</template>
