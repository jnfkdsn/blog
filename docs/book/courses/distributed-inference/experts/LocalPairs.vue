<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["按来源放置","计算均分","两机互换"]
const left=computed(()=>[[0,3,4],[2,3,4],[0,1,5]][pick.value])
const groups=computed(()=>[left.value,[0,1,2,3,4,5].filter(e=>!left.value.includes(e))])
const edges=[[[0,3,5],[0,4,4],[3,4,1]],[[1,2,7],[1,5,1]]]
const loads=[9,8,7,6,5,1]
const skip=(r,u,v)=>groups.value[r].includes(u)&&groups.value[r].includes(v)
const remote=r=>edges[r].reduce((s,[u,v,n])=>s+(skip(r,u,v)?0:n),0)
</script>

<template>
  <figure class="di cp ep" data-demo="LocalPairs">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div v-for="(row,r) in groups" :key="r" class="state">
      <div class="tally"><strong>{{'甲乙'[r]}} · {{row.join('、')}}</strong> 计算 {{row.reduce((s,e)=>s+loads[e],0)}} 项</div>
      <div class="cells" :style="{'--n':edges[r].length}">
        <div v-for="[u,v,n] in edges[r]" :key="v+'-'+u" :class="{mark:!skip(r,u,v)}">{{u}} + {{v}}<br>{{n}} 行</div>
      </div>
      发往{{'乙甲'[r]}} {{remote(r)}} 行
    </div>
    <div class="readout" aria-live="polite">跨机 {{remote(0)+remote(1)}} 行，最忙方向 {{Math.max(remote(0),remote(1))}} 行。</div>
    <figcaption>第一行列当地存储的专家，色格标出仍须跨机的输入组。传输量只数去程。</figcaption>
  </figure>
</template>
