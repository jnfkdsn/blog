<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(2)
const choices=['4 行 · 加','7 行 · 加','7 行 · 减','回到 4 行']
const counts=[1,1,2,2]
const details=['首次跟踪。后端收到加法。','行数改变，仍可用加法图。','符号长度仍适用，布尔条件已变。后端收到减法。','重新选择原先的加法图。']
const current=computed(()=>i.value===2?'x − 1':'x + 1')
</script>

<template>
<figure class="ve vc" data-demo="Guards">
<div class="controls"><button v-for="(tag,j) in choices" :key="tag" :aria-pressed="i===j" @click="i=j">{{tag}}</button></div>
<div class="grid" aria-live="polite">
 <div v-for="(n,j) in counts" :key="j" class="lane" :class="j===i?'safe':''">
 <span class="dim">调用 {{j+1}} · {{choices[j]}}</span><br/>
 <span :class="j===i?'label':''">累计收到 {{n}} 张图</span></div>
</div>
<div class="box"><strong>{{current}}</strong>　{{details[i]}}</div>
<figcaption>逐次切换观察点。实验记录的是后端收到新图的累计次数，没有测量编译开销。</figcaption>
</figure>
</template>
