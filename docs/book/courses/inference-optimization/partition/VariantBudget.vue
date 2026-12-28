<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
const i=ref(1),rate=ref(0)
const plans=computed(()=>{
 const p=[{s:'只留 4',v:17,use:'4、4'},{s:'只留 8',v:15,use:'8、8'}]
 if(i.value)p.push({s:'都留，最小桶',v:21,use:'4、4'},{s:'都留，区分 X、Y',v:13+rate.value*2,use:'8、4'})
 return p
})
const v=computed(()=>Math.min(...plans.value.map(p=>p.v)))
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">多保留一份程序能省多少</div>
    <div class="controls"><button type="button" v-for="(label,j) in ['空间 2','空间 3']" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div><label>每次识别类型的费用 {{rate}}<input type="range" min="0" max="3" step="0.5" v-model.number="rate"></label>
    <div class="canvas"><div v-for="r in plans" :key="r.s" class="readout" :class="{accent:r.v===v}">
<span>{{r.s}}</span><span>{{r.use}}</span><b>总费 {{r.v}}</b></div></div>
<div class="result" aria-live="polite">最低费用 {{v}}。{{i===0?'空间不足以同时保留两者。':rate===1?'识别成本抵消了选择收益。':rate>1?'统一交给 8 更便宜。':'额外的信息能够回本。'}}</div>
  </div>
  <figcaption>中列依次是 X 和 Y 使用的容量。只在区分类型的方案中付识别费。两个都留且统一派给 8 的代价被只留 8 严格支配，未列出。</figcaption>
</figure>
</template>
