<script setup>
import {computed,ref} from 'vue'
import './figures.css'
const t=ref(6)
const n=computed(()=>Math.floor((t.value+1)/4))
const ids = Array.from({length:12},(_,i)=>i)
</script>
<template>
  <figure class="hist-figure">
    <strong>步长 4 的重叠分组与近期窗口</strong>
    <div class="controls">
      <button :disabled="t===0" @click="t--">上一步</button>
      <label for="hist-t">查询位置 {{t}}</label>
      <button :disabled="t===11" @click="t++">下一步</button>
    </div>
    <input id="hist-t" v-model.number="t" min="0" max="11" type="range">
    <div>局部窗口（演示宽度 4）</div>
    <div class="strip">
      <span v-for="s of ids" :key="s" class="tile" :class="{near:s<=t && s>t-4}">{{ s<=t?s:'·' }}</span>
    </div>
    <div v-for="g in [0,1,2]" :key="g">
      条目 {{g}}　{{ g<n?'已完成': t<g*4?'本组待输入':'本组尚缺 '+(4*g+3-t)+' 项' }}
      <div class="strip">
        <span v-for="s of ids" :key="s" class="tile"
          :class="{on:s<=t&&s>=4*g-4&&s<=4*g+3, pending:g>=n}">
          {{ s>=4*g-4&&s<=4*g+3 ? (s<=t?s:'?') : '·' }}
        </span>
      </div>
    </div>
    <div class="summary" aria-live="polite">位置 {{t}} 的查询可直接读 {{Math.min(4,t+1)}} 个局部位置，压缩分支可读 {{n}} 个完整条目。</div>
    <figcaption>数字是已经取得的输入。问号是组中还缺的输入，点表示该行不用或尚未输入。把位置从 6 移到 7，可以看到第二个条目开始可见。真实模型的局部窗口宽 128。</figcaption>
  </figure>
</template>
<style scoped>
.strip{grid-template-columns:repeat(12,1fr)}
.pending.on{border-style:dashed;background:var(--vp-c-bg)}
input{width:100%;margin:0 0 .65rem;accent-color:var(--vp-c-brand-1)}
.controls{justify-content:space-between}button:disabled{opacity:.5;cursor:default}
</style>
