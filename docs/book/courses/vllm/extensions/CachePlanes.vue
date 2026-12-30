<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const i=ref(2)
const cases=[
 ['首次',false,64,0,64,'先取 32 行，下轮再取 32 行。'],
 ['原样重复',true,0,640,0,'完全跳过图片，剩 49 行。'],
 ['只换后缀',true,0,576,32,'从特征表的第 32 行接着读。'],
 ['另换后缀并清编码',true,64,576,32,'完整重算视觉特征，只消费后 32 行。'],
 ['改首项',true,0,0,64,'相同图片，文字前缀失效。'],
 ['再反转像素',false,64,0,64,'占位不变，换用新的视觉结果。'],
 ['清前缀',true,0,0,64,'原图的编码仍然存在。'],
 ['同时清两层',true,64,0,64,'预处理结果仍可使用。']
]
const c=computed(()=>cases[i.value])
</script>

<template>
<figure class="ve vc gen ext" data-demo="CachePlanes">
<div class="controls"><button v-for="(a,n) in cases" :key="n" :aria-pressed="i===n" @click="i=n">{{a[0]}}</button></div>
<div class="swatch"><span>预处理{{c[1]?'命中':'未命中'}}</span><span>编码开销 {{c[2]}} 行</span></div>
<div class="pad">跳过 {{c[3]}} 行，重算 {{689-c[3]}} 行</div>
<div class="strip"><i v-if="c[3]" class="idle" :style="{flex:c[3]}"></i><i :style="{flex:689-c[3]}"></i></div>
<b>64 行视觉特征的使用范围</b>
<div class="strip"><i v-if="c[4]<64" class="idle" :style="{flex:64-c[4]}">跳过 {{64-c[4]}}</i><i v-if="c[4]" class="alt" :style="{flex:c[4]}">取 {{c[4]}} 行</i></div>
<div class="detail" aria-live="polite">{{c[5]}}</div>
<figcaption>切换查看已采集的固定请求。上条带覆盖整个提示，下条带只放大图片区间。</figcaption>
</figure>
</template>
