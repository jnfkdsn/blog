<script setup>
import { ref, computed } from 'vue'
const large = ref(true)
const exposed = ref(false)
const fact = computed(() => large.value || exposed.value ? '⊤' : 'B')
const calls = computed(() => [
  { name: '@small', input: 20 },
  ...(large.value ? [{ name: '@large', input: 120 }] : [])
])
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button :aria-pressed="large" @click="large=!large">{{ large ? '移除' : '加回' }} @large</button>
      <button :aria-pressed="exposed" @click="exposed=!exposed">{{ exposed ? '改回私有' : '公开' }} @id</button>
    </div>
    <small>实参沿调用边进入同一个函数体。B 表示已知小于 100，⊤ 表示没有这项保证。</small>
    <div class="flow">
      <div v-for="call in calls" :key="call.name">{{ call.name }} · {{ call.input }} → {{ call.input < 100 ? 'B' : '⊤' }}</div>
      <div v-if="exposed">未知调用者 → ⊤</div>
    </div>
    <div class="shared">↓<br>{{ exposed ? '公开' : '私有' }} @id · 形参 %v 的抽象值 <b>{{ fact }}</b><br>返回 %v<br>↓</div>
    <div class="flow">
      <div v-for="call in calls" :key="call.name">
        <strong>{{ call.name }} 中的 %r</strong>
        <div>抽象值 <b>{{ fact }}</b> · 具体值 {{ call.input }}</div>
        <small>比较 {{ call.input }} &lt; 100</small>
        <div class="ret">{{ call.name }} 返回 <strong>{{ Number(call.input < 100) }}</strong></div>
      </div>
    </div>
    <div class="result" aria-live="polite">@small 每次从 @id 得到的都是 20，自己返回 1。{{ fact === 'B' ? '现在能证明 %r 小于 100。' : '现在无法从共享的形参状态证明 %r 小于 100。' }}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.shared { text-align: center; border-block: 1px dashed var(--vp-c-divider); padding: .5rem }
.ret { margin-top: .35rem; border-top: 1px solid var(--vp-c-divider); padding-top: .35rem }
</style>
