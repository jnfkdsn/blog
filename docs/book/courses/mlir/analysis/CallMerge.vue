<script setup>
import { ref, computed } from 'vue'
const large = ref(true)
const exposed = ref(false)
const fact = computed(() => large.value || exposed.value ? '⊤' : 'B')
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button :aria-pressed="large" @click="large=!large">{{large?'移除':'加回'}} @large</button>
      <button :aria-pressed="exposed" @click="exposed=!exposed">{{exposed?'改回私有':'公开'}} @id</button>
    </div>
    <small>实参沿不同调用边进入同一个函数体</small>
    <div class="flow">
      <div>@small · 20 → B</div>
      <div v-if="large">@large · 120 → ⊤</div>
      <div v-if="exposed">未知调用者 → ⊤</div>
    </div>
    <div class="shared">↓<br>{{exposed?'公开':'私有'}} @id　形参 %v = <b>{{fact}}</b><br>返回 %v<br>↓</div>
    <div class="flow">
      <div>@small 结果 <b>{{fact}}</b></div>
      <div v-if="large">@large 结果 <b>{{fact}}</b></div>
    </div>
    <div class="result" aria-live="polite">在 @small 内，具体返回值始终是 20。{{fact==='B'?'现在能证明它小于 100。':'现在无法从返回格证明它小于 100。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.shared {text-align:center; border-block:1px dashed var(--vp-c-divider);padding:.5rem}
</style>
