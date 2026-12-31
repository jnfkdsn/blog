<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["两批","三批","慢链路三批","慢链路四批"]
const m=computed(()=>[2,3,3,4][pick.value])
const t=computed(()=>pick.value>1?34:28)
const step=computed(()=>Math.max(10,t.value/m.value))
const repeat=computed(()=>Math.max(t.value,m.value*10))
const fixed=computed(()=>(2*m.value-1)*step.value+t.value)
const grouped=computed(()=>repeat.value+(m.value-1)*10+t.value)
const show=x=>Number(x.toFixed(2))
const style=i=>({left:i*step.value/52*100+'%',width:10/52*100+'%'})
</script>

<template>
  <figure class="di cp ep" data-demo="PingPong">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">注意力设备 · 每次计算十拍</div>
    <div class="ruler">
      <i v-for="i in m+1" :key="i" :class="{alt:i===m+1}" :style="style(i-1)">{{i>m?'0′':i-1}}</i>
    </div>
    <div class="note">第 0 批返回时刻 {{t}}，下一层开始于 {{show(m*step)}}</div>
    <div class="ruler"><i :style="{width:t/52*100+'%'}">往返 {{t}}</i>
      <i class="alt" :style="style(m)">0′</i></div>
    <div class="readout" aria-live="polite">启动间隔 {{show(step)}} 拍。每周期注意力空闲 {{show(step-10)}} 拍。</div>
    <div class="note">只执行两层，最后一批的返回时刻</div>
    <div class="tally"><b>等间隔启动</b><span>{{show(fixed)}} 拍</span></div>
    <div class="tally"><b>层内每十拍启动</b><span>{{show(grouped)}} 拍</span></div>
    <figcaption>上方两行使用同一条 52 拍的时间轴。0′ 是第 0 批的下一层，单程通信在两组条件中分别用 4 和 7 拍。下方的两种安排都在第 {{show(repeat)}} 拍启动第二层。</figcaption>
  </figure>
</template>
