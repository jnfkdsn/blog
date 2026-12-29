<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const step=ref(64)
const b=computed(()=>step.value*Math.ceil(530/step.value))
const pack=computed(()=>(b.value-530)*2048)
const n=x=>x.toLocaleString('en-US')
</script>

<template>
<figure class="ve hy" data-demo="Alignment">
<div class="controls"><button v-for="(v,j) in [16,64,128]" :key="v" :aria-pressed="v===step" @click="step=v">{{['只按 16','本机 64','假设 128'][j]}}</button></div>
<div aria-live="polite">
<div class="hy-row"><strong>全注意力</strong><span class="hy-value">{{b}} 个位置</span></div>
<div class="hy-band"><span style="flex:1"/></div>
<div class="hy-row"><strong>递推层</strong><span class="label">一份状态</span></div>
<div class="hy-band"><span class="hy-teal" style="flex:530"/><span class="hy-empty" :style="{flex:b-530}"/></div>
<div class="hy-row"><span>有效 1,085,440 字节</span><span>补齐 {{n(pack)}} 字节</span></div>
<div class="hy-note">{{b-step}} 个位置仍放不下。按 {{step}} 对齐，每层页长 {{n(2048*b)}} 字节，空余 {{(100*(b-530)/b).toFixed(2)}}%。</div>
</div>
<figcaption>两条带按相同的单层页宽绘制。斜纹为空余。只有中间一档取自实测，其他档用于单独改变对齐条件。</figcaption>
</figure>
</template>
