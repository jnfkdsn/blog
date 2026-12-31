<script setup>
import "./context.css"
import { ref, computed } from "vue"
const j=ref(0)
const steps=computed(()=>[0,1,2,3].map(r=>(4+r-j.value)%4))
</script>

<template>
  <figure class="di cp" data-demo="BlockRing">
    <div class="choose"><button v-for="(s,i) in ['第 0 轮','第 1 轮','第 2 轮','第 3 轮']" :key="s" :aria-pressed="i===j" @click="j=i">{{s}}</button></div>
    <div class="legend">查询行不动。每块下一站是右邻，最右侧回到进程 0。</div>
    <div class="matrix" style="grid-template-columns:repeat(4,1fr)">
    <span v-for="k in 4" :key="k">进程 {{k-1}}</span>
    <span v-for="(x,r) in steps" :class="x>r?'mute':x===r?'orange':'blue'" :key="'v'+r">块 {{x}}<b>{{x>r?'跳过':x===r?'三角':'全用'}}</b></span>
    </div>
    <div class="readout" aria-live="polite">进程 1 处理块 {{steps[1]}}。{{['三角掩码，发给进程 2。','全部可见，发给进程 2。','本地跳过，完整环仍要转发给进程 2。进程 2 也跳过。','本地跳过，最后一轮无需再发。'][j]}}</div>
    <figcaption>四个连续时间段对齐切分。完整环只示意块的传递，不计时。</figcaption>
  </figure>
</template>
