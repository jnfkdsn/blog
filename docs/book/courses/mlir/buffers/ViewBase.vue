<script setup>
import { ref, computed } from 'vue'
const p = ref(1)
const via = computed(() => 1+3*p.value)
const root = computed(() => 2+2*via.value)
</script>

<template>
  <section class="bench" aria-label="同一组参数，两种坐标基准">
    <strong>同一组参数，两种坐标基准</strong>
    <div class="bar">逻辑坐标 p <button v-for="n in [0,1,2,3]" :key="n" :aria-pressed="p===n" @click="p=n">{{n}}</button></div>
    <div class="flow">
      <div><b>subview</b><br>U[1 + 3 × {{p}}] = U[{{via}}]<br>↓ 经过 U 的布局<br> X[2 + 2 × {{via}}] = <b>X[{{root}}]</b></div>
      <div><b>reinterpret_cast</b><br>直接取 X 为数据基准<br>↓ 使用给定偏移与步长<br> X[1 + 3 × {{p}}] = <b>X[{{via}}]</b></div>
    </div>
    <small>每条线从 X[0] 延伸到 X[31]，竖线标出两次访问。</small>
    <div v-for="x in [root,via]" :key="x" class="ruler"><span :style="{left:(100*x/31)+'%'}">{{x}}</span></div>
    <div class="result" aria-live="polite">X 每格存自己的编号。两次读出 <b>({{root}}, {{via}})</b>。</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.ruler{position:relative;margin:1rem .85rem .3rem;height:2.3rem;border-bottom:2px solid var(--vp-c-divider)}
.ruler span{position:absolute;bottom:0;transform:translateX(-50%);color:var(--tone);text-align:center;font-family:var(--vp-font-family-mono)}
.ruler span:after{content:'';display:block;height:.9rem;border-left:2px solid;margin-left:50%}
</style>
