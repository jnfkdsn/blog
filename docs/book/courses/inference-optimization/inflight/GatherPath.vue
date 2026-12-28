<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import tree from '../../../../../examples/inference-optimization/results/inflight/tree.json'
const mode=ref(2)
const test=computed(()=>tree.data.tests[mode.value])
const keep=computed(()=>test.value.trace.keep)
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同样的保留长度，读到哪些词元？</div>
    <div class="controls"><button type="button" v-for="(label,i) in ['保留一行','保留两行','保留三行']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div v-for="(label,k) in ['按所选路径','只截断长度']" :key="k" class="meter">
     <b>{{label}}</b>
     <div class="stepbar"><span v-for="(v,j) in keep" :key="j" :class="{yes:!k||v===j,warn:k&&v!==j}">行 {{k?j:v}} → {{tree.data.nodes[k?j:v]}}</span></div>
    </div>
    <div class="result" aria-live="polite">共同输入 {{test.trace.output[keep.length-1]}} 后，两者的 TV 为 {{test.same_call.tv.toFixed(6)}}。<br>最高分编号 {{test.same_call.top.join(' 与 ')}}</div>
  </div>
  <figcaption>只画新段。上排按接受路径从旧树复制到连续空间，下排直接保留开头的等长区间。</figcaption>
</figure>
</template>
