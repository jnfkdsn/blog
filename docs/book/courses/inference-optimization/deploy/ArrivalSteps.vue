<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const k=ref(0)
const data=[[[.2,18.1,60,60],[18.3,37.5,61,64],[37.7,58.05,46,60]],[[.2,28.1,44,64],[28.4,69.37,73,128]]]
const d=computed(()=>data[k.value])
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">第 2 号请求在哪一步得到首项</div>
    <div class="controls"><button v-for="(s,i) in ['00 不读、细表','11 读取、粗表']" :key="s" :aria-pressed="k===i" @click="k=i">{{s}}</button></div>
    <div class="readout" style="position:relative">0 ms<span style="position:absolute;left:31.42857%;transform:translateX(-50%)">22 ms 到达</span><span>70 ms</span></div>
    <div class="track" style="height:25px;position:relative">
      <i v-for="([a,b],j) in d" :key="j" :class="{dim:j!==d.length-1}" :style="{position:'absolute',left:100*a/70+'%',width:(b-a)*100/70+'%',height:'100%'}"/>
      <i style="position:absolute;left:31.42857%;width:2px;height:100%" class="gold"/>
    </div>
    <div v-for="([a,b,q,m],j) in d" :key="j" class="meter">
      <div :class="{'focus-text':j===d.length-1}">第 {{j+1}} 步 · {{q}} 行{{q===m?'，无需填充':'补到 '+m+' 行'}}{{j===d.length-1?'，含第 2 号请求':''}}</div>
    </div>
    <div class="result" aria-live="polite">{{k?'28.36':'37.53'}} ms 开始登记，{{k?'69.37':'58.05'}} ms 返回首项。首词延迟 {{k?'47.37':'36.05'}} ms。</div>
  </div>
  <figcaption>竖线标出预定到达，深色是含这条请求的执行区间。两次回放的时刻从各自负载起点计算。</figcaption>
</figure>
</template>
