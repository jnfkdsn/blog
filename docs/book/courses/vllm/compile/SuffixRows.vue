<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const score=ref(true),mode=ref(0)
const b=computed(()=>score.value?300:128)
const table=['PIECEWISE · 513','PIECEWISE · 512','FULL · 512','NONE']
const takes=computed(()=>mode.value===1||mode.value===3)
</script>

<template>
<figure class="ve vc" data-demo="SuffixRows">
<div class="box"><strong>601 个有效位置 · 窗口 128</strong>
 <div class="controls"><button :aria-pressed="score" @click="score=!score">{{score?'槽 7 改成普通生成':'槽 7 要提示分数'}}</button></div>
 <div class="dim">提示一 · 原 300 项，保留 {{b}} 项</div>
 <div class="stack"><span v-if="!score" style="flex:172" class="dash"/><span :style="{flex:b}" class="history"/></div>
 <div class="dim">提示二 · 原 300 项，保留 128 项</div>
 <div class="stack"><span style="flex:172" class="dash"/><span style="flex:128" class="history"/></div>
 <span class="metric" aria-live="polite">含解码行，后段共 {{129+b}} 行</span>
</div>
<div class="box bottom"><strong>另一个批次 · 401 行，描述中填至 512</strong>
 <div class="controls"><button v-for="(s,j) in table" :key="s" :aria-pressed="mode===j" @click="mode=j">{{s}}</button></div>
 <div class="lane" :class="takes?'safe':'warn'" aria-live="polite">{{takes?'建立后段批次，保留 229 行':'未建立裁剪批次，沿整批执行'}}</div>
</div>
<figcaption>上图固定满足分段重放的条件。下图按钮中的数字为裁剪阈值。两组数据来自独立的模型状态测试。</figcaption>
</figure>
</template>
