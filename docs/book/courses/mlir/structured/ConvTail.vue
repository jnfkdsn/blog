<script setup>
import {ref,computed} from 'vue'
const r=ref(2), tail=ref(true)
const base=computed(()=>tail.value ? 984 : 976)
const size=computed(()=>tail.value ? 4 : 8)
const hit=t=>r.value===-1 || (t>=r.value && t<r.value+size.value)
</script>
<template>
  <section class="bench" aria-label="一维卷积的输入区间">
    <div class="bar">
      <button :aria-pressed="!tail" @click="tail=false">完整块</button>
      <button :aria-pressed="tail" @click="tail=true">尾块</button>
    </div>
    <div class="bar">
      <button v-for="v in [0,1,2,-1]" :key="v" :aria-pressed="r===v" @click="r=v">{{v===-1?'全部偏移':'r='+v}}</button>
    </div>
    <small>上行是输出坐标，下行是输入坐标。着色位置参与本次更新。</small>
    <div class="line" :style="{gridTemplateColumns:'repeat('+(size+2)+',1fr)'}">
      <span v-for="k in size" :key="k" class="out">{{base+k-1}}</span>
      <span v-for="k in size+2" :key="'x'+k" class="in" :class="{on:hit(k-1)}">{{base+k-1}}</span>
    </div>
    <div class="result" aria-live="polite">输出 {{size}} 项　输入 {{base+Math.max(0,r)}} 至 {{base+size-1+(r===-1?2:r)}}，共 {{size+(r===-1?2:0)}} 项。</div>
  </section>
</template>
<style scoped>
@import '../rewriting/workbench.css';
.line{display:grid;gap:3px;margin:.65rem 0;container-type:inline-size}
.line span {border-radius:5px;background:var(--vp-c-bg);font-size:clamp(.56rem,3.87cqi,.92rem);text-align:center;padding:.36rem 0;letter-spacing:-.04em}
.line .in {grid-row:2;color:var(--vp-c-text-3)}
.line .on,.line .out {color:var(--tone);font-weight:650}
.line .on {background:var(--vp-c-brand-soft);box-shadow:inset 0 0 0 1px var(--tone)}
</style>
