<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const n=ref(60)
const fine=[1,2,3,4,8,12,16,28,32,44,60,64],coarse=[1,2,3,4,8,16,32,64]
const rows=computed(()=>[fine,coarse].flatMap(grid=>[n.value,n.value-16].map(x=>[x,grid.find(m=>m>=x)])))
const v=computed(()=>rows.value.map(r=>r[1]))
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">同样命中一页，主干的工作量能差多少</div>
    <div class="controls"><button v-for="k in [60,44,32,17]" :key="k" :aria-pressed="n===k" @click="n=k">{{k}} 项</button></div>
    <div v-for="([q,m],i) in rows" :key="i" class="smallrow">
      <span>{{['细 · 不读','细 · 复用','粗 · 不读','粗 · 复用'][i]}}</span>
      <div class="track"><i :style="{width:q/64*100+'%'}"/><i class="dim" :style="{width:(m-q)/64*100+'%'}"/></div>
      <span class="number">{{q}} / {{m}}</span>
    </div>
    <div class="result" aria-live="polite">主干行的变化，细表 {{v[1]-v[0]}}，粗表 {{v[3]-v[2]}}。交互为 {{v[3]-v[2]-v[1]+v[0]}} 行。</div>
  </div>
  <figcaption>每行右侧为有效行数和主干行数，灰色表示填充。四个请求均实测命中十六个位置。</figcaption>
</figure>
</template>
