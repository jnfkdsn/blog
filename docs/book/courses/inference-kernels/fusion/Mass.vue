<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const shift=ref(2)
const local=[1+Math.exp(-2),1+Math.exp(-1)]
const groups=computed(()=>[1000,1000-shift.value].map((p,i)=>{
 const factor=Math.exp(p-Math.max(1000,1000-shift.value))
 return {p,factor,d:local[i],mass:local[i]*factor}
}))
const denom=computed(()=>groups.value[0].mass+groups.value[1].mass)
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">两个词表分片如何对齐尺度 <span class="label">每片两个词元</span></div>
<label class="line">最大值之差 {{shift}} <input type="range" v-model.number="shift" min="-6" max="6"></label>
<div class="options"><button v-for="n of [-4,0,2,6]" :aria-pressed="shift===n" @click="shift=n">差 {{n}}</button></div>
<div v-for="(g,i) in groups" class="group">
<div class="line"><b>{{i?'B':'A'}}　[{{g.p}}, {{g.p-(i?1:2)}}]</b><span class="label">局部和 {{g.d.toFixed(4)}}</span></div>
<div class="strip"><i :style="{width:(g.mass/1.4*100)+'%'}"></i></div>
<div class="line"><span>缩放 × {{g.factor.toFixed(4)}}</span><b>{{g.mass.toFixed(4)}}</b></div>
</div>
<div class="answer" aria-live="polite">公共最大值为 {{Math.max(1000,1000-shift)}}，缩放后总和为 {{denom.toFixed(4)}}。A 的第一个词元分数始终为 1000，概率为 {{(100*groups[0].factor/denom).toFixed(2)}}%。</div>
</div><figcaption>移动 B 的整组分数。两片各自的局部和始终不变。条长表示换到统一尺度后，各片对分母的贡献。</figcaption></figure>
</template>
<style scoped>
.group{background:var(--vp-c-bg-soft);padding:3px 12px;border-radius:8px;margin:10px 0;font-size:14px}
.ker .strip{background:var(--edge)}.group+.group .strip i{background:#cf8626}
</style>
