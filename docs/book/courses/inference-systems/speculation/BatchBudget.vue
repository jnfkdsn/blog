<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const cost=ref(3)
const fee=ref(false)
const options=computed(()=>{
 const arr=[]
 for(let b=1;b<=3;b++) for(let a=1;a<=3;a++){
   const total=a+b, bin=Math.ceil(total/2)*2
   const g=2+[0,7/8,49/32][b-1]+[0,3/4,9/8][a-1]
   const time={2:2,4:cost.value,6:5}[bin]+(fee.value?(b-1)*.75:0)
   arr.push({b,a,g,time,bin,rate:g/time})
 }
 return arr.sort((x,y)=>y.rate-x.rate||x.time-y.time)
})
const rows=computed(()=>[2,4,6].map(n=>options.value.find(x=>x.bin===n)))
</script>

<template>
  <figure class="restore-fig">
    <div class="opts">
      <button v-for="x in [3,4]" :key="x" :aria-pressed="cost===x" @click="cost=x">四行档耗时 {{x}}</button>
      <button :aria-pressed="fee" @click="fee=!fee">B 每项另付 0.75</button>
    </div>
    <div class="cells"><b>档位</b><b>B，A</b><b>时间</b><b>速度</b></div>
    <div class="cells" v-for="r in rows" :key="r.bin">
      <span>{{r.bin}}</span><span class="blue">{{r.b}}，{{r.a}}</span><span>{{r.time}}</span>
      <b :class="r===options[0]?'teal':''">{{r.rate.toFixed(3)}}</b>
    </div>
    <div class="note" aria-live="polite">最快分配为 B {{options[0].b}} 行、A {{options[0].a}} 行。每单位时间预计交付 {{options[0].rate.toFixed(3)}} 项。</div>
    <figcaption>枚举九种分法，按总行数向上进入可容纳它的最小档位。各档只展示其中最快的分配。时间采用假设值。</figcaption>
  </figure>
</template>
