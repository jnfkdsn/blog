<script setup>
import "./context.css"
import { ref, computed } from "vue"
const b=ref(0),idx=ref(0),extra=ref(0)
const limit=computed(()=>[216,224,244][b.value])
const used=computed(()=>[0,1].map(r=>108+(idx.value?128:112-8*r)+(extra.value===r+1?8:0)))
const msg=computed(()=>used.value.map((x,j)=>x>limit.value?'秩 '+j+' 超出 '+(x-limit.value):'').filter(Boolean).join('，')||'两侧都能容纳')
</script>

<template>
  <figure class="di cp" data-demo="MovingPeak">
    <div class="choose"><button v-for="(s,i) in ['每侧 216','每侧 224','每侧 244']" :key="s" :aria-pressed="i===b" @click="b=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['只计有效记录','整页分配']" :key="s" :aria-pressed="i===idx" @click="idx=i">{{s}}</button></div>
    <div class="choose"><button v-for="(s,i) in ['无其他任务','另占秩 0','另占秩 1']" :key="s" :aria-pressed="i===extra" @click="extra=i">{{s}}</button></div>
    <div v-for="(v,j) in used" :key="j"><div class="tally"><b>进程 {{j}}</b><span :class="{hot:v>limit}">{{v}} / {{limit}} U</span></div>
    <div class="bar"><i style="width:43.2%"></i><i class="extra" :style="{width:((v-108)*.4)+'%'}"></i></div></div>
    <div class="readout" aria-live="polite">{{msg}}。</div>
    <figcaption>每条以 250 U 为满格。左段是源，右段是目标和其他任务的预留。还没有加收发缓冲。</figcaption>
  </figure>
</template>
