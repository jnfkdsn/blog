<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const index=ref(0), reversed=ref(false)
const cases=[['北京',20.722824,15.500081],['编译器',0.887202,12.489182]]
const d=computed(()=>cases[index.value])
const diff=computed(()=>(d.value[1]-d.value[2])*(reversed.value?-1:1))
const score=computed(()=>1/(1+Math.exp(-diff.value)))
</script>

<template>
<figure class="ve vc gen ext" data-demo="RankHead">
<div class="controls">
<button v-for="(a,i) in cases" :key="i" @click="index=i" :aria-pressed="index===i">{{a[0]}}</button>
<button :aria-pressed="reversed" @click="reversed=!reversed">交换分类权重的相减顺序</button></div>
<div v-for="i in 2" :key="i" class="trace"><b>{{i===1?'yes':'no'}}</b><div style="flex:1"><span class="bar" :style="{width:d[i]/21*100+'%'}"></span></div>{{d[i].toFixed(4)}}</div>
<div class="detail" aria-live="polite">{{reversed?'no − yes':'yes − no'}} = {{diff.toFixed(4)}}<br><b>sigmoid → {{score.toFixed(8)}}</b></div>
<div class="strip"><i class="alt" :style="{flex:score}"></i><i class="idle" :style="{flex:1-score}"></i></div>
<figcaption>绿色长度表示分类头输出。交换顺序后得到原分数的补数。图中使用保留六位小数的 logits。</figcaption>
</figure>
</template>
