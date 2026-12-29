<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0)
const labels=['128 行原样','仅替换首层','替换各层注意力','仅替换投影输入','撤销所有替换']
const values=[['28.750','29.000'],['28.875','29.000'],['29.000','28.750'],['28.875','28.750'],['28.750','29.000']]
const v=computed(()=>values[i.value])
const choice=computed(()=>Number(v.value[0])>Number(v.value[1])?12095:26081)
</script>

<template>
<figure class="ve vc" data-demo="Localize">
<div class="controls"><button v-for="(s,j) in labels" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="box"><div class="dim">128 行主干 · 28 层的注意力输出</div>
<div class="stack"><span v-for="n in 28" :key="n" style="flex:1" :class="i===2||i===1&&n===1?'history':'solid'"/></div>
<div class="lane" :class="i===3?'safe':''">词表投影输入 · {{i===3?'替换成基线两行':'取当前计算的两行'}}</div></div>
<div class="lane" aria-live="polite">12095 得 {{v[0]}}　26081 得 {{v[1]}}<span class="metric">B 选择 {{choice}}</span></div>
<figcaption>绿色部分取自 64 行基线，蓝色保留 128 行路径的结果。替换位置在注意力输出缓冲或词表投影入口，残差始终沿当前路径计算。</figcaption>
</figure>
</template>
