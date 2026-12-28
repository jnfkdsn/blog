<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const i=ref(0)
const data=[[32,32,718228,1276981,'0.00694','0.01815'],[44,32,0,1253433,'0.01103','0.01430'],[44,64,0,0,'0','0']]
const d=computed(()=>data[i.value])
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">先换建页批次，再换后缀的执行规格</div>
    <div class="controls"><button v-for="(s,j) in ['原始复用','更换建页批次','再换 64 行图']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
    <div class="readout">建页 {{d[0]}} 行 → 本轮执行 {{d[1]}} 行</div>
    <div v-for="([part,j,size]) in [['前缀',2,16],['后缀',3,28]]" :key="j" class="meter">
      <div class="readout">{{part}} {{size}} 个位置<b>{{d[j]}} 项不同</b></div>
      <div class="track"><i :style="{width:d[j]/(size*28*2*8*128)*100+'%'}"/></div>
    </div>
    <div class="result" aria-live="polite">当前分布距离 {{d[4]}}，再读入 319 后为 {{d[5]}}。</div>
  </div>
  <figcaption>三次都只计算 28 个新位置。横条表示该区段全部有效 KV 元素中，与 44 行完整重算不同的比例。</figcaption>
</figure>
</template>
