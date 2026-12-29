<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(1)
const trials=[['exact',33,293,'28.875','28.750'],['cold',64,264,'28.875','28.750'],['wide',128,235,'28.750','29.000'],['small',33,177,'28.875','28.750']]
const v=computed(()=>trials[i.value])
const winner=computed(()=>i.value===2?26081:12095)
</script>

<template>
<figure class="ve vc" data-demo="Capacity">
<div class="controls"><button v-for="(s,j) in ['加 33 行档','默认 64 行','去掉 64 行档','最多 32 行']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="box">
 <div class="label">{{v[0]}} · {{i===3?'NONE':'PIECEWISE'}} · {{v[1]}} 行</div>
 <div class="stack"><span style="flex:16" class="solid"/><span style="flex:17" class="history"/><span v-if="v[1]>33" :style="{flex:v[1]-33}" class="dash"/><span v-if="v[1]<128" :style="{flex:128-v[1]}"/></div>
 A 16 行　B 17 行　填充 {{v[1]-33}} 行
 <div class="grid"><div class="lane">启动捕获 {{v[2]}} 次</div><div class="lane">首批重放 {{i===3?0:29}} 次</div></div>
</div>
<div class="grid" aria-live="polite"><div v-for="(w,k) in [12095,26081]" :key="w" :class="winner===w?'lane safe':'lane warn'">编号 {{w}}<span class="metric">{{v[3+k]}} {{winner===w?'· 选中':''}}</span></div></div>
<figcaption>固定 A 与 B 的输入、顺序和投影行。横向总宽代表 128 行。斜纹表示填充，留白的部分没有执行。</figcaption>
</figure>
</template>
