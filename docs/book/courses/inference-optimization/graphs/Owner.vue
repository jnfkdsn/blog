<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import modes from '../../../../../examples/inference-optimization/results/graphs/modes.json'
const now=ref(1)
const result=modes.data.output
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">A 的第一行分数保存到了哪里</div>
    <div class="controls"><button v-for="(s,i) in ['首批 A、B','刷新后 C、A']" :key="s" :aria-pressed="i===now" @click="now=i">{{s}}</button></div>
    <div aria-live="polite">
     <div class="pair">
       <div class="lit">逐算子整图的输出存储 S<br/><strong>{{now?'C':'A'}} · {{result.top[now]}}</strong></div>
       <div>独立副本 P<br/><strong>A · {{result.top[0]}}</strong></div>
     </div>
     <div class="pair">
       <div>↑ 视图指向 S<br/>最高分编号 {{result.top[now]}}</div>
       <div>↑ 快照指向 P<br/>最高分编号 {{result.top[0]}}</div>
     </div>
     <div class="result">两份记录相差 {{now?result.changed:0}} 项。{{now?'原视图读到的是 C 的分数。':'两种保存方式都能看到 A。'}}</div>
    </div>
  </div>
  <figcaption>数字是最高分词元编号。切换到最后一次输入，列表持有的视图仍然指向原位置，独立副本保留了当初的值。</figcaption>
</figure>
</template>

<style scoped>
.pair+.pair{margin-top:7px}
</style>
