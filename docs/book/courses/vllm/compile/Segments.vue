<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const idx=ref(1)
const old=ref(false)
const j=computed(()=>idx.value*2)
const normal=computed(()=>idx.value===0?'词嵌入 → 第 0 层 QKV 投影、归一化和旋转':idx.value===28?'第 27 层输出投影与 MLP → 末端归一化':'第 '+(idx.value-1)+' 层输出投影与 MLP → 第 '+idx.value+' 层 QKV 投影、归一化和旋转')
</script>

<template>
<figure class="ve vc" data-demo="Segments">
<div class="controls"><button v-for="(k,i) in [0,1,15,28]" :key="k" :aria-pressed="idx===k" @click="idx=k">{{['起点','跨第 0、1 层','跨第 14、15 层','末段'][i]}}</button></div>
<div class="stack"><span v-for="i in 57" :key="i" :style="{flex:i-1===j?7:1}" :class="i-1===j?'accent':i%2?'solid':'history'"/></div>
<div class="flow" aria-live="polite">
 <div class="lane safe" v-if="idx">段 {{j-1}} · 第 {{idx-1}} 层　{{old?'注意力内部更新':'KV 更新 → 注意力'}}</div>
 <div class="lane warn"><strong>段 {{j}} · 交给编译器</strong><br/>{{normal}}</div>
 <div class="lane safe" v-if="idx<28">段 {{j+1}} · 第 {{idx}} 层　{{old?'注意力内部更新':'KV 更新 → 注意力'}}</div>
</div>
<div class="controls"><button :aria-pressed="old" @click="old=!old">{{old?'查看 0.36.0':'查看 0.11.2'}}</button><span class="dim">{{old?'0.11.2':'0.36.0'}}　29 个普通段，28 个注意力段</span></div>
<figcaption>蓝色与橙色表示普通段，橙色放大当前选段。色块只标顺序，不表示耗时。</figcaption>
</figure>
</template>
