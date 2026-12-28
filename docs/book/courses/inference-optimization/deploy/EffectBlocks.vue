<script setup>
import { ref } from "vue"
import "./plots.css"
const k=ref(0)
const data=[[.053,3.928,.103,.198,.226,-.131],[1.368,-1.502,-.355,1.797,.560,.314]]
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">时间交互在不同组之间怎样波动</div>
    <div class="controls"><button v-for="(n,i) in [44,60]" :key="n" :aria-pressed="i===k" @click="k=i">{{n}} 项</button></div>
    <div v-for="(v,i) in data[k]" :key="i" class="smallrow">
      <span>进程 {{i<3?1:2}} · {{1+i%3}}</span>
      <div class="track" style="position:relative"><i style="position:absolute;left:50%;width:1px;bottom:0;top:0;background:var(--quiet)"/><i :class="{gold:v<0}" :style="{marginLeft:50+Math.min(0,v)*12.5+'%',width:Math.abs(v)*12.5+'%'}"/></div>
      <span class="number">{{v>0?'+':''}}{{v.toFixed(3)}}</span>
    </div>
    <div class="result" aria-live="polite">最小 {{Math.min(...data[k])}} ms，最大 {{Math.max(...data[k])}} ms。主干行数交互为 {{k?'+16':'−16'}} 行。</div>
  </div>
  <figcaption>中心线为零，两端为正负 4 ms。每一条是四轮配对差中之差的平均值。相同颜色表示相同符号。</figcaption>
</figure>
</template>
