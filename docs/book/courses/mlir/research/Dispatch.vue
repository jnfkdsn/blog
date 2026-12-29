<script setup>
import { computed, ref } from 'vue'
const version = ref(0), cols = ref(3)
const cases = [
  {label:'对齐 · 自动', offset:0, wide:true},
  {label:'对齐 · 通用版', offset:0, wide:false},
  {label:'偏移一项', offset:4, wide:false}
]
const run = computed(()=>cases[version.value])
</script>

<template>
  <section class="bench device-plot domain study" aria-label="两份转置代码的编译前提和实际调用">
    <strong>同一份转置内核的三组调用</strong>
    <div class="bar"><button v-for="(c,i) in cases" :key="i" :aria-pressed="version===i" @click="version=i">{{c.label}}</button></div>
    <div class="path">
      <div class="start"><span>输入地址除以 16 的余数为 {{run.offset}}</span><b> ↓ {{ version===1 ? '主动放宽输入约束' : '按地址选择' }}</b></div>
      <div class="duo">
        <div v-for="v in [true,false]" :key="String(v)" class="variant" :class="{active:v===run.wide}">
          <b>{{v?'normal':'fallback'}}</b>
          <span>{{v?'输入对齐 16 字节':'无额外对齐承诺'}}</span>
          <span>↓</span>
          <span>读布局 {{v?'[4, 1]':'[1, 1]'}}</span>
          <span>↓</span>
          <span>PTX 静态加载</span>
          <span>{{v?'2 × 4 项':'8 × 1 项'}}</span>
          <b>{{v===run.wide?'已选用':run.offset?'不适用':'也可用'}}</b>
        </div>
      </div>
    </div>
    <div class="bar">有效列数<button v-for="n in [2,3]" :key="n" :aria-pressed="cols===n" @click="cols=n">{{n}}</button></div>
    <div class="result" aria-live="polite">调用 {{run.wide?'normal':'fallback'}}，列号 2 {{cols===2?'被遮住，填 0':'有效，取 src[65]'}}。<b>dst[34] = {{cols===2?'0':'66'}}</b>。<br><small>图中重现设备记录。输入依次为 1 到 1024。</small></div>
  </section>
</template>

<style scoped>
@import './study.css';
.start,.variant {display:grid;gap:.25rem;text-align:center}
.path {font-size:.88rem;line-height:1.4}
.start {margin:.8rem 0 .55rem}
.variant {border:1px solid var(--vp-c-divider);padding:.62rem .15rem;border-radius:8px;background:var(--vp-c-bg);color:var(--vp-c-text-2)}
.variant.active {background:var(--vp-c-brand-soft);border-color:currentColor;color:var(--tone)}
.variant b:last-child {margin-top:.3rem}
.study .bar {margin:.8rem 0 .2rem}
</style>
