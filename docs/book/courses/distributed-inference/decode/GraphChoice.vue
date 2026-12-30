<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const right=ref(1)
const n=ref(3)
const sets=[[2,4,8],[2,8],[2]]
const sizes=computed(()=>sets[right.value].filter(x=>x>=n.value))
const bucket=computed(()=>n.value===0?0:sizes.value[0])
</script>
<template>
  <figure class="di" data-demo="GraphChoice">
<div class="choose"><button v-for="(s,i) in sets" :key="i" :aria-pressed="right===i" @click="right=i">右侧 {{s.join('、')}}</button></div>
<label>左侧有效输入 {{n}} 行<input type="range" v-model.number="n" min="0" max="8" aria-label="左侧有效行数"></label>
<div class="pair"><div>左侧可用<br>{{sets[0].filter(k=>k>=n).join('、')}}</div><div>右侧可用<br>{{sets[right].join('、')}}</div></div>
<div class="readout" aria-live="polite">{{bucket===0?'双方都空，跳过本次前向':bucket?'共同选 '+bucket+' 行，每侧等长时共补 '+(2*bucket-n)+' 行':'没有共同规格，回退动态执行'}}。</div>
<figcaption>右侧无有效输入。只考虑需要同一桶的方案，假定收发缓冲已能覆盖实际路由量。</figcaption>
  </figure>
</template>
