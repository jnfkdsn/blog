<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const addr=ref(0x1009)
const target=computed(()=>addr.value&~1)
const ok=computed(()=>target.value%4===0)
</script>
<template>
<figure class="ckt">
 <div class="top">1000 · jalr a0, 0(a0)<span class="small">十六进制</span></div>
 <div class="bar">旧 a0 <button v-for="v in [0x1009,0x100b,0x1005]" :key="v" :aria-pressed="addr===v" @click="addr=v">{{v.toString(16)}}</button></div>
 <div class="grid" style="grid-template-columns:1fr 1fr">
  <div class="tile"><span class="small">清掉位 0 后的目标</span>{{target.toString(16)}}</div>
  <div class="tile"><span class="small">候选链接地址</span>1004</div>
  <div class="tile hot">PC → {{ok?target.toString(16):'1000'}}</div>
  <div class="tile hot">a0 → {{ok?'1004':addr.toString(16)}}</div>
 </div>
 <div class="answer" aria-live="polite">{{!ok?'跳转未提交。故障发生在 1000。':target===4104?'跳转已提交。下一次取回 ret。':'跳转已提交。下一次取指在 1004 失败。'}}</div>
</figure>
</template>
