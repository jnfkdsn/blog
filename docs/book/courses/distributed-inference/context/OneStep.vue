<script setup>
import "./context.css"
import { ref, computed } from "vue"
const i=ref(0)
const labels=computed(()=>[['本地','缺查询','缺查询','本地'],['在秩 0','在秩 1','在秩 0','在秩 1'],['留在 0','1 → 0','0 → 1','留在 1']][i.value])
</script>

<template>
  <figure class="di cp" data-demo="OneStep">
    <div class="choose"><button v-for="(s,j) in ['本地输入','查询聚集','交回结果']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="matrix" style="grid-template-columns:1fr 1fr 1fr">
    <span>查询头</span><span>偶数 KV</span><span>奇数 KV</span>
    <template v-for="r in [0,1]" :key="r"><span>{{r?'4–7':'0–3'}}</span><span v-for="k in [0,1]" :key="k" :class="k===r?'blue':i?'orange':'mute'">{{labels[2*r+k]}}</span></template>
    </div>
    <div class="readout" aria-live="polite">{{['缺两块。每组只看到了部分历史。','每秩发 1024 B 查询，四块都能计算。','每秩发 1040 B 局部答案，同一行的两份在头所有者处合并。'][i]}}</div>
    <figcaption>每个格表示一组查询头对一片历史的贡献。矩阵位置不变，文字显示计算或传输的位置。</figcaption>
  </figure>
</template>
