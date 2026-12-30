<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const pairs=[
  [[0.047904, 7.104224, 7.194944, 9.76768, 9.891456], [0.125952, 9.449472, 0.342624, 2.937408, 9.50272]],
  [[0.09488, 7.204512, 7.249824, 9.823328, 9.938592], [0.05808, 10.096352, 0.18368, 2.749216, 10.137536]],
  [[0.075968, 6.872064, 6.928512, 9.480032, 10.868736], [0.063488, 11.490304, 0.189664, 2.86384, 11.548096]],
  [[0.059392, 8.797184, 8.849536, 11.398848, 11.512832], [1.780672, 8.72032, 0.171744, 2.750656, 8.781024]]
]
const n=ref(1)
const sample=computed(()=>pairs[n.value])
const overlap=computed(()=>{
 const [a,b,c,d]=sample.value[1]
 return Math.max(0,Math.min(b,d)-Math.max(a,c))
})
const diff=computed(()=>sample.value[0][4]-sample.value[1][4])
</script>
<template>
  <figure class="di" data-demo="PairedStreams">
<div class="choose"><button v-for="(v,i) in [1,3,24,27]" :key="v" :aria-pressed="n===i" @click="n=i">第 {{v}} 对</button></div>
<div class="keys"><span>矩阵乘</span><span>回传到主机</span></div>
<div class="state">
<div v-for="(r,j) in sample" :key="j" class="trace">{{j?'并发':'串行'}} · 共同耗时 {{r[4].toFixed(3)}} ms
<div v-for="u in [0,2]" :key="u" class="rail"><i :class="{alt:u===2}" :style="{left:r[u]*100/12+'%',width:(r[u+1]-r[u])*100/12+'%'}"></i><em :style="{left:r[4]*100/12+'%'}"></em></div>
</div></div>
<div class="readout" aria-live="polite">并发时交集 {{overlap.toFixed(3)}} ms。与串行相比{{diff>0?'节省':'增加'}} {{Math.abs(diff).toFixed(3)}} ms。</div>
<figcaption>同一对样本的两次执行分别以自己的起始事件对齐。每行范围 0–12 ms，竖线为等待两项完成后的结束事件。</figcaption>
  </figure>
</template>
<style scoped>
.rail em{position:absolute;top:0;bottom:0;border-right:2px solid var(--vp-c-text-1)}.trace+.trace{margin-top:17px}
</style>
