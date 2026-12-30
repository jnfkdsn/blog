<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const accepted=ref(1)
const keep=computed(()=>8+accepted.value)
const tail=computed(()=>['替代词',' 975','替代词','额外词'][accepted.value])
</script>
<template>
  <figure class="di" data-demo="VerifyTail">
<div class="choose"><button v-for="n in [0,1,2,3]" :key="n" :aria-pressed="accepted===n" @click="accepted=n">接受 {{n}} 个</button></div>
<div class="legend">两级都从长度 7 开始，左侧省略已有前缀</div>
<div class="pair"><div v-for="(id,j) in [11864,646,12,50]" :key="id" :class="j<=accepted?'active':'bad'">位置 {{7+j}} · {{id}}<br>{{j<=accepted?'保留':'丢弃'}}</div></div>
<div class="readout" aria-live="polite">暂写 11 项，保留 {{keep}} 项。下一次在位置 {{keep}} 输入{{tail}}。</div>
<figcaption>默认是文中的贪心例子。其他按钮假设目标模型给出了不同的预测，只推算长度。</figcaption>
  </figure>
</template>
