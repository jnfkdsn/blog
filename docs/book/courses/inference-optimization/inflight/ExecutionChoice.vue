<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const mode=ref(0),end=ref(6)
const available=computed(()=>[32,48].map(n=>n>=[32,40,56][mode.value]))
const finish=computed(()=>Math.max(2,end.value)+5)
const result=computed(()=>mode.value===2?'两套程序都不覆盖，需要备用实现。':mode.value===1?'仅 48 行可用，确认 8 行填充可隔离。':finish.value===9?'两套程序可同时算完。':finish.value<9?'等待小程序更早完成。':'改用大程序更早完成。')
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">等待 32 行程序还是切换到 48 行？</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['32 行输入','40 行输入','56 行输入']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <label>小程序的上次下载结束于 {{end}}<input type="range" min="0" max="10" v-model.number="end"></label>
    <div v-for="(f,i) in [finish,9]" class="meter" :key="i">
    <div class="readout"><b>{{[32,48][i]}} 行程序</b><span>{{available[i]?'计算结束于 '+f:'超出范围'}}</span></div>
    <div class="lane"><template v-if="available[i]"><i style="width:13.333%;opacity:.4"></i><i :style="{left:(i?2:f-5)*100/15+'%',width:(i?7:5)*100/15+'%'}"></i></template></div>
    </div><div class="result" aria-live="polite">{{result}}</div>
  </div>
  <figcaption>假设两套输入都可立即上传，填充安全。两行是互斥方案，共用 0 到 15 的标尺。浅色为上传，深色为计算，中间空白为等待。</figcaption>
</figure>
</template>
