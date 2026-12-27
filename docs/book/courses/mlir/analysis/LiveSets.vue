<script setup>
import { ref, computed } from 'vue'
const edit=ref(false)
const exit=computed(()=>edit.value?'∅':'{x}')
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button :aria-pressed="!edit" @click="edit=false">合流后算 v + x</button>
      <button :aria-pressed="edit" @click="edit=true">改算 v + v</button>
    </div>
    <div class="map" aria-live="polite">
      <div class="node">入口传来 c 和 x，定义 one<br>按 c 分支<br>出口 {x, one}</div>
      <div class="fork">
        <div class="node">↙　左块<br>入口 {x, one}<br><code>a = x + one</code><br>分支传 a<br>出口 <b>{{exit}}</b></div>
        <div class="node">右块　↘<br>入口 <b>{{edit?'{one}':'{x, one}'}}</b><br>分支传 one<br>出口 <b>{{exit}}</b></div>
      </div>
      <div class="node">合流块入口 <b>{{exit}}</b><br>参数 v 在块首定义，返回 v + {{edit?'v':'x'}}<br>出口 ∅</div>
    </div>
    <div class="result">{{ edit?'右块不再需要 x。左块仍用 x 定义 a。':'右块从未直接使用 x，仍然要为合流块保留它。' }}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.map { text-align:center }
.node { background:var(--vp-c-bg); border:1px solid var(--vp-c-divider); border-radius:.6rem; padding:.5rem }
.fork { display:grid;grid-template-columns:1fr 1fr;gap:.5rem; margin:.5rem 0; align-items:stretch }
.fork code {font-size:.83em}
</style>
