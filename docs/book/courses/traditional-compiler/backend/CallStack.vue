<script setup>
import { ref, computed } from 'vue'
const steps = [
  ['调用前', 41, [], '宿主即将调用 bridge(5)。'],
  ['进入', 41, ['回到宿主'], 'call 压入返回地址，进入 bridge。'],
  ['保存', 41, ['回到宿主', '旧 rbx = 41'], '把宿主的 41 存在栈上，rbx 可以借用了。'],
  ['算出 6', 6, ['回到宿主', '旧 rbx = 41'], '现在 rbx 保存 5 + 1。参数 7 另放在 edi。'],
  ['再调用', 6, ['回到宿主', '旧 rbx = 41', '回到 bridge'], '刚进入 outside。它若借用 rbx，返回前必须还原 6。'],
  ['回到加法', 6, ['回到宿主', '旧 rbx = 41'], 'outside 已返回 7。bridge 把 6 加进 eax，得到 13。'],
  ['归还', 41, ['回到宿主'], 'pop 恢复 41。返回值 13 还在 eax。'],
  ['返回', 41, [], 'ret 回到宿主，栈指针和 rbx 都回到了起初的状态。']
]
const i = ref(0)
const step = computed(() => steps[i.value])
</script>
<template>
  <figure aria-label="栈与寄存器的八个时刻" class="call-stack">
    <nav aria-label="调用过程">
      <button v-for="([label],j) in steps" :key="j" :aria-pressed="i===j" @click="i=j">{{ label }}</button>
    </nav>
    <div class="observed" aria-live="polite">
      <div class="regs"><b>rbx = {{ step[1] }}</b><b>rsp mod 16 = {{ 8*(step[2].length%2) }}</b></div>
      <div class="base">高地址 · 调用前的边界 <strong v-if="!step[2].length">← rsp</strong></div>
      <div v-for="j in 3" :key="j" class="slot" :class="{used:step[2][j-1]}">
        <small>−{{8*j}}</small>
        <span>{{ step[2][j-1] || '未占用' }}</span>
        <strong v-if="j===step[2].length">← rsp</strong>
      </div>
      <div class="base">低地址 ↓</div>
      <figcaption>{{ step[3] }}</figcaption>
    </div>
  </figure>
</template>
<style scoped>
.call-stack{border:1px solid var(--vp-c-divider);border-radius:12px;margin:20px 0;padding:14px;font-size:14px}
nav,.regs{display:flex;gap:6px;flex-wrap:wrap}
button{padding:3px 8px;border:1px solid var(--vp-c-divider);border-radius:6px}
button[aria-pressed=true],.used{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1)}
.regs{justify-content:space-between;margin:15px 0;font-family:var(--vp-font-family-mono)}
.base,.slot:not(.used){color:var(--vp-c-text-2);font-size:13px}
.slot{display:grid;grid-template-columns:2.1rem 1fr auto;align-items:center;border:1px solid var(--vp-c-divider);padding:6px;margin:3px 0}
figcaption{line-height:1.7;margin-top:10px;min-height:3.4em}
</style>
