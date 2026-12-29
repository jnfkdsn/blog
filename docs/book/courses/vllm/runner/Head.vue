<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const data=[[0.0302189,0.0312274,0.0419331,0.0154796,0.0018769,0.0026905,0.1205589,0.0454697,0.0022782,0.1668587,0.1608912,0.0018284,0.0668993,0.0016305,0.040507,0.0332079,0.2364436],[0.0048538,0.0019421,0.0053567,0.0010238,0.0002108,0.0003736,0.0087165,0.0008938,0.0015669,0.0034237,0.00512,0.0013119,0.0062695,0.8576548,0.010239,0.0069739,0.0523441,0.0317251]]
const t=ref(1), i=ref(13)
const p=computed(()=>data[t.value])
function choose(n){ t.value=n;i.value=n?13:16 }
</script>

<template>
<figure class="ve" data-demo="Head">
<div class="controls"><button v-for="(label,n) in ['提示末行 · 位置 16','追加一项 · 位置 17']" :key="n" @click="choose(n)" :aria-pressed="t===n">{{label}}</button></div>
<div style="display:flex;align-items:end;height:116px;gap:3px;border-bottom:1px solid var(--edge)" aria-hidden="true">
<span v-for="(x,n) in p" :key="n" :class="i===n?'accent':n<16?'solid':'history'" :style="{flex:1,height:Math.max(1,x*100)+'%'}"></span>
</div>
<div class="subtitle dim"><span>位置 0</span><span>位置 {{p.length-1}}</span></div>
<input v-model.number="i" aria-label="选择键的位置" type="range" min="0" :max="p.length-1"/>
<div aria-live="polite" class="box">位置 {{i}} · 页 {{i<16?1:2}} · 槽 {{16+i}}<br/>头 0 权重 <b class="extra">{{(p[i]*100).toFixed(3)}}%</b> · {{t===1&&i<17?'来自上次前向':'本轮写入'}}</div>
<figcaption>横向按逻辑位置排列，满高为 100%。小于一像素的柱保留一像素。橙色表示所选键，数值由首层实际操作数复算。</figcaption>
</figure>
</template>
