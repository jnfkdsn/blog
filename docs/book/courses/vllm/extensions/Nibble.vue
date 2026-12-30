<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const idx=ref(1)
const slot=[0,4,1,5,2,6,3,7]
const scales=[0.006103515625,0.0080413818359375,0.00437164306640625,0.0060882568359375,0.004360198974609375,0.005046844482421875,0.006641387939453125,0.0044097900390625]
const words=[0x658416c9,0x88976788]
const part=(v,n)=>(v>>>(4*n))&15
const codes=computed(()=>words.map(w=>part(w,slot[idx.value])))
</script>

<template>
<figure class="ve vc gen ext" data-demo="Nibble">
<b>选择输出通道</b>
<div class="controls"><button v-for="k in 8" :key="k" @click="idx=k-1" :aria-pressed="idx===k-1">通道 {{k-1}}</button></div>
<div v-for="(v,i) in words" :key="v">
{{i?'零点':'权重'}}字 · 从低位到高位
<div class="coords" style="--columns:8"><b v-for="k in 8" :key="k" :class="{on:k-1===slot[idx]}">{{part(v,k-1).toString(16).toUpperCase()}}</b></div>
</div>
<div class="detail" aria-live="polite">右移 {{4*slot[idx]}} 位，再取低四位<br>({{codes[0]}} − {{codes[1]}}) × {{scales[idx].toFixed(8)}}<br><b>重建值 {{((codes[0]-codes[1])*scales[idx]).toFixed(6)}}</b></div>
<figcaption>按文件的真实整数取位，乘法用完整步长。图中最低位在左，和常规十六进制字符串反向。</figcaption>
</figure>
</template>
