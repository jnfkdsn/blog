<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const labels=['同步即时','异步即时','同步编译','异步编译','异步修改']
const pick=ref(3)
const asyncMode=computed(()=>[1,3,4].includes(pick.value))
const first=computed(()=>[2,3].includes(pick.value))
const graph=computed(()=>pick.value>=2)
</script>

<template>
<figure class="ve vc gen rgx" data-demo="BatchProof">
<div class="controls"><button v-for="(m,i) in labels" :key="m" :aria-pressed="pick===i" @click="pick=i">{{m}}</button></div>
<div class="tape"><strong>首批</strong><span>A · 16</span><span>B · 17</span><span class="sel">{{first?'分段 64':'无图 33'}}</span>重放 {{first?29:0}} 次</div>
<div class="trace"><span class="slot sel">安排首批</span><span :class="['slot',asyncMode?'cut':'ok']">{{asyncMode?'再调度 A':'确认首批'}}</span><span class="slot">{{asyncMode?'确认首批':'再调度 A'}}</span></div>
<div class="tape"><strong>安排第二批时</strong><span class="sel">页 1 · A</span><span>页 2 · {{asyncMode?'B':'空闲'}}</span><span>页 3 · {{asyncMode?'B':'A'}}</span><span>页 4 · {{asyncMode?'A':'空闲'}}</span></div>
<div class="readout" aria-live="polite">A 的输入 6602 在位置 16，写槽 {{asyncMode?64:48}}。{{graph?'一行整图，重放一次。':'一行即时执行，不重放。'}}</div>
<figcaption>记录取自五次独立运行。页号跟着确认次序变，首批填充跟着执行策略变。图中的先后指主机观察到的顺序。</figcaption>
</figure>
</template>
