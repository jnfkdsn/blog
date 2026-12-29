<script setup>
import '../schedule/schedule.css'
import {ref} from 'vue'
const d=ref(96)
</script>

<template>
<figure class="ve" data-demo="Backend">
<div class="controls"><button v-for="i in [96,128,130]" :key="i" @click="d=i" :aria-pressed="d===i">头维 {{i}}</button></div>
<div class="pair wide-box" aria-live="polite">
<div class="box"><b>FlashAttention</b><br/>8 的倍数，且在本例范围内<br/><span :class="d===130?'extra':'label'">{{d===130?'拒绝':'通过头维检查'}}</span></div>
<div class="box"><b>FlashInfer</b><br/>支持 64、128、256、512<br/><span :class="d===128?'label':'extra'">{{d===128?'通过头维检查':'拒绝'}}</span></div>
</div><figcaption>只比较单项检查。通过后，还要检查精度、块大小、设备能力和其他组合约束。</figcaption>
</figure>
</template>
