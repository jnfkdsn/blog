<script setup>
import {ref,computed} from 'vue'
const n=ref(2048), quarter=ref(false), memory=ref(false)
const jobs=[
  [128,1,'early','all',6.930,11.412],
  [128,1,'early','slice',2.790,9.205],
  [128,1,'high','all',6.035,10.760],
  [128,1,'high','slice',2.582,9.354],
  [128,1,'stock','all',13.371,66.545],
  [128,1,'stock','slice',8.808,63.727],
  [128,32,'early','all',6.756,11.365],
  [128,32,'early','slice',3.612,9.631],
  [128,32,'high','all',5.748,10.783],
  [128,32,'high','slice',3.266,9.742],
  [128,32,'stock','all',13.544,66.596],
  [128,32,'stock','slice',10.347,64.465],
  [2048,1,'early','all',80.840,43.512],
  [2048,1,'early','slice',3.168,9.150],
  [2048,1,'high','all',56.525,33.463],
  [2048,1,'high','slice',3.080,9.309],
  [2048,1,'stock','all',86.820,104.127],
  [2048,1,'stock','slice',9.512,63.838],
  [2048,512,'early','all',80.380,43.459],
  [2048,512,'early','slice',20.282,17.402],
  [2048,512,'high','all',57.674,33.459],
  [2048,512,'high','slice',15.224,15.236],
  [2048,512,'stock','all',89.941,103.795],
  [2048,512,'stock','slice',28.611,73.457]
]
const edits=computed(()=>quarter.value?n.value/4:1)
const rows=computed(()=>jobs.filter(([count,e])=>count===n.value&&e===edits.value))
const field=computed(()=>memory.value?5:4)
const max=computed(()=>Math.max(...rows.value.map(row=>row[field.value])))
</script>

<template>
  <section class="bench device-plot domain study" aria-label="按规模和编辑范围比较整份与局部编译">
    <div class="bar">函数数 <button v-for="v in [128,2048]" :key="v" :aria-pressed="n===v" @click="n=v">{{v}}</button></div>
    <div class="bar">编辑数 <button :aria-pressed="!quarter" @click="quarter=false">1</button>
    <button :aria-pressed="quarter" @click="quarter=true">{{n/4}}（四分之一）</button></div>
    <div class="bar">
     <button :aria-pressed="!memory" @click="memory=false">墙钟时间</button>
     <button :aria-pressed="memory" @click="memory=true">峰值驻留内存</button>
    </div>
    <small>每项取 12 轮中位数。本图在当前六项内按最大值缩放。</small>
    <div v-for="row in rows" :key="row[2]+row[3]">
     <div class="cap"><span>{{row[2]}} · {{row[3]==='all'?'全量':'局部'}}</span>
     <b>{{row[field].toFixed(3)}} {{memory?'MiB':'ms'}}</b></div>
     <div class="track"><div :style="{width:(100*row[field]/max)+'%',background:row[3]==='all'?'var(--tone)':'var(--vp-c-text-3)'}"></div></div>
    </div>
    <div class="result" aria-live="polite">全量重新提交 {{n}} 个函数，局部重新提交 {{edits}} 个。{{memory?'峰值包含进程与工具本身的开销。':'计入进程启动和读写，未计入寻找受影响函数的代价。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
