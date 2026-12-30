<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const wide=ref(false), j=ref(8)
const w=computed(()=>wide.value?16:8)
const r=computed(()=>Math.floor(j.value/w.value))
const c=computed(()=>j.value%w.value)
</script>

<template>
<figure class="ve vc gen ext" data-demo="GridAxes">
<div class="controls">
<button :aria-pressed="!wide" @click="wide=false">方图</button>
<button :aria-pressed="wide" @click="wide=true">长图</button>
<button v-for="n in [8,32,63]" :key="n" :aria-pressed="j===n" @click="j=n">行 {{n+544}}</button>
</div>
<b>合并后的 {{64/w}} × {{w}} 网格</b>
<div class="coords" :style="{'--columns':w}" style="gap:2px">
<i v-for="k in 64" :key="k" :class="k===j+1?'on':Math.floor((k-1)/w)===r?'live':''" style="padding:0;aspect-ratio:1.7;border-radius:2px"></i>
</div>
<div class="detail" aria-live="polite">图内第 {{r}} 行、第 {{c}} 列<br><b>三轴 (544, {{544+r}}, {{544+c}})</b><br>第 608 行从 {{544+w}} 继续</div>
<figcaption>蓝色格是选中的特征，绿色是同一行的其他特征。行列均从零开始。</figcaption>
</figure>
</template>
