<script setup>
import { ref } from "vue"
import "./plots.css"
const index=ref(0)
const bytes=[16384,8192,32], times=[616.16,635.25,578.97]
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">把计算边界从投影移到选词之后</div>
    <div class="controls"><button v-for="(s,i) in ['FP32 分数','BF16 分数','最高分列号']" :aria-pressed="index===i" :key="s" @click="index=i">{{s}}</button></div>
    <div class="stepbar"><span>GPU 重排</span><span class="yes">CPU 投影{{['','与转型','与选词'][index]}}</span><span>{{index===2?'GPU 收到列号':'GPU 选词'}}</span></div>
    <div class="meter" v-for="[s,n] in [['GPU 到 CPU',32768],['CPU 到 GPU',bytes[index]]]" :key="s">
      <div class="readout">{{s}}<b>{{n.toLocaleString('en-US')}} 字节</b></div>
      <div class="track"><i :style="{width:n/32768*100+'%',minWidth:'1px'}" /></div>
    </div>
    <div class="result" aria-live="polite">合计 {{32768+bytes[index]}} 字节。包含两次传输与选词的中位时间为 {{times[index]}} µs。</div>
  </div>
  <figcaption>四行实测。横条只表示传输量，32 字节以最小一像素显示。图中没有计入常驻权重的准备。</figcaption>
</figure>
</template>
