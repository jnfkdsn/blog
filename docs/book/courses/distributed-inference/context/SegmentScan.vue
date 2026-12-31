<script setup>
import "./context.css"
import { ref, computed } from "vue"
const order=ref(0),entry=ref(1)
const s=computed(()=>entry.value*5)
const mid=computed(()=>order.value?s.value*3+4:s.value*2+1)
const end=computed(()=>6*s.value+(order.value?9:7))
</script>

<template>
  <figure class="di cp" data-demo="SegmentScan">
    <div class="choose"><button v-for="(s,i) in ['入口 0','入口 5']" :key="s" :aria-pressed="i===entry" @click="entry=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['先乘 2 再加 1','先乘 3 再加 4']" :key="s" :aria-pressed="i===order" @click="order=i">{{s}}</button></div>
    <div class="path"><span>入口 {{s}}</span>→<span>{{order?'×3 + 4':'×2 + 1'}}</span>→<span>{{mid}}</span>→<span>{{order?'×2 + 1':'×3 + 4'}}</span>→<span>出口 {{end}}</span></div>
    <div class="readout" aria-live="polite">整段为 6s + {{order?9:7}}。若只记录零初态的出口，将漏掉 {{s*6}}。</div>
    <figcaption>切换执行顺序会改变加法项。改变入口不会改变段变换。</figcaption>
  </figure>
</template>
