<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const choice=ref(4)
const cases=[['基础',[0],0],['仅 11',[11],1],['仅 22',[22],1],['两个 22',[22,22],4],['11 与 22',[11,22],3],['基础与 11',[0,11],3],['三者混批',[0,11,22],2]]
const ids=computed(()=>cases[choice.value][1])
const kinds=computed(()=>new Set(ids.value.filter(Boolean)).size)
const count=computed(()=>kinds.value+Number(kinds.value>0&&ids.value.includes(0)))
const cap=computed(()=>ids.value.length===3?4:ids.value.length)
</script>

<template>
<figure class="ve vc gen ext" data-demo="AdapterGraphs">
<div class="controls"><button v-for="(q,i) in cases" :key="i" :aria-pressed="choice===i" @click="choice=i">{{q[0]}}</button></div>
<b>解码输入 · 一条请求一行</b>
<div class="strip"><i v-for="i in cap" :key="i" style="flex:1" :class="i>ids.length?'idle':ids[i-1]?'alt':''">{{i>ids.length?'填充':ids[i-1]||'基础'}}</i></div>
需要 {{kinds}} 份增量，分派计数 {{count}}
<div class="detail" aria-live="polite">容量 {{cap}} · LoRA 档位 {{count}}<br><b>实际重放图 {{cases[choice][2]}}</b></div>
<figcaption>只看各组的第二次前向。计算类别和填充从本批推导，重放编号来自同一次设备记录。</figcaption>
</figure>
</template>
