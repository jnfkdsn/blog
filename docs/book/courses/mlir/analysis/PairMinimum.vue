<script setup>
import { ref, computed } from 'vue'
const early=ref(false)
const pairs=computed(()=> early.value ? [[99,99],[99,100],[100,99]] : [[99,99],[99,100],[100,99],[100,100]])
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button :aria-pressed="!early" @click="early=false">先合流</button>
      <button :aria-pressed="early" @click="early=true">先算最小值</button>
    </div>
    <small>只列出 99、100 组成的输入对。每条路径上有一项已抽象为 ⊤，因此两项都等于 99 也在考虑范围内。</small>
    <div class="grid">
      <div v-for="[x,y] in pairs" :key="x+'-'+y" :class="{extra:x===y}">
        <small>{{x!==y?'实际路径':x===99?'单条路径抽象时已有':'逐分量合流后新增'}}</small>
        <span class="mono">({{x}}, {{y}}) → {{Math.min(x,y)}}</span>
      </div>
    </div>
    <div class="result" aria-live="polite">{{early?'两条边各自提供 B。':'分别合并两个参数后，已无法排除 (100,100)。'}}
      <br><b>{{early?'合并单个结果，比较恒真。':'可能得到 100，保留比较。'}}</b>
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(10rem,100%),1fr));gap:.5rem;margin-top:.7rem}
.grid div {padding:.6rem;background:var(--vp-c-bg);border:1px solid var(--tone);border-radius:.5rem}
.grid .extra {border:1px dashed var(--vp-c-text-2);background:transparent}
</style>
