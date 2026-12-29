<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const slot=ref(64),head=ref(0),v=ref(false)
const off=computed(()=>Math.floor(slot.value/16)*32768+head.value*256+slot.value%16*2048+(v.value?128:0))
</script>

<template>
<figure class="ve" data-demo="Stride">
<div class="controls"><button v-for="n in [64,65,66,16,47,48]" :key="n" @click="slot=n" :aria-pressed="slot===n">槽 {{n}}</button></div>
<label>KV 头 {{head}}<input type="range" min="0" max="7" v-model.number="head" aria-label="KV 头号"/></label>
<div class="controls"><button :aria-pressed="!v" @click="v=false">K</button><button :aria-pressed="v" @click="v=true">V</button></div>
<div class="box" aria-live="polite">
<div class="label">页 {{Math.floor(slot/16)}} · 头 {{head}} · 页内位置 {{slot%16}}</div>
<div class="mono">{{Math.floor(slot/16)}} × 32768 + {{head}} × 256 + {{slot%16}} × 2048 + {{v?128:0}}</div>
<div>元素 {{off}} 至 {{off+127}}<br/>起始字节偏移 <b>{{2*off}}</b></div></div>
<figcaption>从本层 KV 张量的首地址算起。改变头号移动 256 个元素，切到相邻词元移动 2048 个元素。K 和 V 各有 128 个分量。</figcaption>
</figure>
</template>
