<script setup>
import "./context.css"
import { ref, computed } from "vue"
const method=ref(0),layout=ref(1)
const count=computed(()=>layout.value?4:2)
const heads=computed(()=>8-8/count.value)
const bytes=computed(()=>heads.value*(method.value?260:1028))
</script>

<template>
  <figure class="di cp" data-demo="Latent">
    <div class="choose"><button v-for="(s,i) in ['两片','四片']" :key="s" :aria-pressed="i===layout" @click="layout=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['后投影','先投影']" :key="s" :aria-pressed="i===method" @click="method=i">{{s}}</button></div>
    <div class="path"><span>局部 512 维</span>→<span>{{method?'投影至 128 维':'合并 512 维'}}</span>→<span>{{method?'合并 128 维':'投影至 128 维'}}</span></div>
    <div class="legend">每个进程回传 {{heads}} 个远端头，不计自发自收</div>
    <div class="tally"><b>回传字节</b>{{bytes}} B</div>
    <div class="bar"><i :style="{width:100*bytes/(6*1028)+'%'}"></i></div>
    <div class="tally"><b>全组投影次数</b>{{method?8*count:8}}</div>
    <div class="bar"><i class="extra" :style="{width:(method?count*25:25)+'%'}"></i></div>
    <div class="readout" aria-live="polite">每个进程要用 {{method?8:8/count}} 个头的投影矩阵。</div>
    <figcaption>取 8 个头、一行新查询。BF16 向量与 FP32 统计量一起交换。条长分别以 6168 B 和 32 次为满格。</figcaption>
  </figure>
</template>
