<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(1)
const on=computed(()=>i.value===2)
const ranks=computed(()=>on.value?[16,8]:[-1,-1])
</script>

<template>
<figure class="ve vc" data-demo="HeadMatch">
<div class="controls"><button v-for="(s,j) in ['未启用','仅打开开关','显式写头数']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="box">
 <div class="dim">联合投影最后一维的 4096 列</div>
 <div class="stack"><span style="flex:2" class="solid"/><span style="flex:1" class="history"/><span style="flex:1" class="dash"/></div>
 <div class="grid"><div class="lane" v-for="(h,j) in ranks" :class="on?'safe':'warn'" :key="j">{{j?'K · 1024 列':'Q · 2048 列'}}<div class="code">输入 [T, {{h}}, 128]<br/>模式 [T, {{j?8:16}}, 128]</div></div></div>
 <div class="dim">V · 1024 列，直接传给后续计算</div>
</div>
<div class="grid" aria-live="polite"><div class="lane">匹配记录<span class="metric">{{on?'1，1，0':i===1?'0，0，0':'未执行该 Pass'}}</span></div><div class="lane">首批融合内核<span class="metric">{{on?28:0}} 次</span></div></div>
<figcaption>三个数字按实际调用目标 Pass 的顺序排列。设备执行次数从另外一次加载产物后的跟踪取得。</figcaption>
</figure>
</template>
