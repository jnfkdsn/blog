<script setup>
import { ref } from 'vue'
const k=ref(2), t=ref(1)
function change(n){ k.value=n; t.value=Math.min(t.value,n) }
const states=[10,7,15]
</script>

<template>
  <section class="bench" aria-label="跟踪 C[1,2] 的每次写回">
    <strong>跟踪 C[1,2] 的每次写回</strong>
    <div class="bar">K <button v-for="n in [0,1,2]" :key="n" :aria-pressed="k===n" @click="change(n)">{{n}}</button></div>
    <div class="bar">完成的乘加 <button v-for="n in k+1" :key="n" :aria-pressed="n===t+1" @click="t=n-1">{{n-1}}</button></div>
    <div class="flow">
      <div v-for="n in k+1" :key="n" :class="{selected:n===t+1}">
        <small>{{['从 D 复制','k = 0','k = 1'][n-1]}}</small>
        {{['初值','10 + 3 × (−1)','7 + 4 × 2'][n-1]}}<br>
        <b>{{n<=t+1?states[n-1]:'待写入'}}</b>
      </div>
    </div>
    <div class="result" aria-live="polite">此刻 C[1,2] = <b>{{states[t]}}</b>。{{t===k?'归约结束，Z 的这一格将是 '+(states[t]+4)+'。':'下一轮仍从这一格读起。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.bench .flow .selected{border-color:var(--tone);background:var(--vp-c-brand-soft)}
</style>
