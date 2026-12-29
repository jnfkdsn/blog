<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const f=ref(1), n=ref(160)
const modes=['即时执行','图捕获后']
const max=computed(()=>f.value?330.125:430.125)
const need=computed(()=>56*Math.ceil(n.value/32))
const steps=computed(()=>Math.floor(max.value/56)*32)
</script>

<template>
<figure class="ve vc gen rgx" data-demo="MappedBudget">
<div class="controls"><button v-for="(s,j) in modes" :key="s" :aria-pressed="j===f" @click="f=j">{{s}}</button></div>
<div class="controls"><button v-for="s in [160,161,192,224,225]" :key="s" :aria-pressed="n===s" @click="n=s">{{s}} 页</button></div>
<div class="run" v-for="[s,x] in [['理论字节',1.75*n],['物理映射',need],['KV 预算',max]]" :key="s"><span>{{s}}</span><div><i :class="s==='KV 预算'?'cool':s==='物理映射' && need>max?'hot':''" :style="{width:x/4.7+'%'}"></i></div><b>{{+x.toFixed(2)}}</b></div>
<div class="readout" aria-live="polite">{{n}} 页，每层要 {{2*Math.ceil(n/32)}} MiB，28 层共 {{need}} MiB。{{need>max?'超过预算。':'能装下。'}} 本组最多 {{steps}} 页。</div>
<figcaption>条长以 MiB 为单位。固定一种执行条件，比较 160 和 161 页，观察每一层同时跨过映射粒度的代价。</figcaption>
</figure>
</template>
