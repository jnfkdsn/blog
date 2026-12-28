<script setup>
import { ref } from 'vue'
const mode = ref(0)
const names=['原程序','少一次写','没有屏障','部分到达']
const notes=['有写者，所有线程都执行屏障，随后才读。','线程 2 跳过写入。没有值可供发布。','两次访问之间没有建立跨线程的先行关系。','只有线程 0、1 参加，不满足整组同步的条件。']
</script>

<template>
  <section class="bench device-plot" aria-label="从写槽 2 到读槽 2">
    <strong>从写槽 2 到读槽 2</strong>
    <div class="bar"><button v-for="(s,i) in names" :key="s" @click="mode=i" :aria-pressed="mode===i">{{s}}</button></div>
    <small>上方是屏障前的路径，下方是预定的消费。只分析依赖，不执行错误版本。</small>
    <div class="cells"><span v-for="i in [0,1,2,3]" :key="i" :class="{on:i===2&&mode!==1,edge:i===2&&mode===1}"><small>线程 {{i}}</small>{{i===2&&mode===1?'跳过':'写 '+[9,10,0,0][i]}}</span></div>
    <div class="cells" :style="{'--n':mode===3?2:1}"><span :class="mode>=2?'edge':'on'">{{mode===3?'0、1 到达':mode===2?'缺少同步':'全部到达 · 共享写入可见'}}</span><span v-if="mode===3" class="edge">2、3 绕过</span></div>
    <div class="cells"><span v-for="t in [0,1,2,3]" :key="t" :class="{on:!mode&&t===1,edge:mode&&t===1,dim:t>1}">{{t>1?'不读':'读槽 '+(t+1)}}</span></div>
    <div class="result" aria-live="polite">{{notes[mode]}}</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
