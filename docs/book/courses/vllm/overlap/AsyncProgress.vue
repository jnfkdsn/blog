<script setup>
import './overlap.css'
import {ref,computed} from 'vue'
const which=ref(0),i=ref(2)
const series=[
 [['登记',16,0,0,0,'首批还缺整份提示。'],['安排 ①',16,16,16,1,'预订第一项输出，编号尚未确认。'],['安排 ②',16,17,17,2,'位置 16 将读第一项，第二项也已预订。'],['确认 ①',17,17,1,1,'确认 6602，撤去一个占位和 16 行在途输入。']],
 [['登记',55,0,0,0,'第一批最多放 32 行。'],['安排 ①',55,32,32,0,'还差 23 行提示，首块没有输出占位。'],['安排 ②',55,55,55,1,'末块会生成第一项。'],['确认 ①',55,55,23,1,'首块没有有效采样，保留末块的占位。'],['安排 ③',55,56,24,2,'第三批已可以安排一行解码。'],['确认 ②',56,56,1,1,'第二批的 23 行结清，确认 198。']]
]
const rows=computed(()=>series[which.value])
const d=computed(()=>rows.value[i.value])
const labels=['已知 K','已安排 C','在途 F','占位 P']
</script>

<template>
<figure class="ve" data-demo="AsyncProgress">
<div class="controls"><button v-for="(x,j) in ['16 行提示','55 行分块']" :key="x" :aria-pressed="which===j" @click="which=j;i=1">{{x}}</button></div>
<div class="controls"><button v-for="(r,j) in rows" :key="j" :aria-pressed="i===j" @click="i=j">{{r[0]}}</button></div>
<div aria-live="polite">
<div class="amounts"><div v-for="(k,j) in labels" :key="k" class="box">{{k}}<b class="stat">{{d[j+1]}}</b></div></div>
<div class="subtitle">输入位置 · 从 0 开始</div>
<div class="strip" style="height:24px">
<span v-if="d[2]>d[3]" class="history" :style="{flex:d[2]-d[3]}"/>
<span v-if="d[3]" class="solid" :style="{flex:d[3]}"/>
<span class="dash" :style="{flex:d[1]+d[4]-d[2]}"/>
</div>
<div class="subtitle"><span class="label">已确认批的输入 {{d[2]-d[3]}}</span><span class="focus">在途 {{d[3]}}</span><span class="extra">待安排 {{d[1]+d[4]-d[2]}}</span></div>
<div class="box">K + P − C = {{d[1]}} + {{d[4]}} − {{d[2]}} = {{d[1]+d[4]-d[2]}}</div>
<div class="hint">{{d[5]}}</div></div>
<figcaption>每次以 K + P 的长度画满一行，斜纹是这个前缀里还没有安排的输入。尚未检查长度上限、批预算和页容量。</figcaption>
</figure>
</template>
