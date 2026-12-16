<script setup>
import { ref, computed } from 'vue'
import data from '../../../../../examples/programming-languages/semantics/results/types.json'

const step = ref(0)
const labels = ['初始', 'a ↦ b → c', 'b ↦ c', 'c ↦ d']
const names = ['a', 'b', 'c', 'd']
const rows = data.twice
const row = computed(() => rows[step.value])
const render = t => t.replaceAll('->', '→')
const pending = ['a = b → c，a = c → d', 'b → c = c → d', 'c = d', '全部满足']
</script>

<template>
  <figure class="unify">
    <div role="group" aria-label="按合一次序查看代换">
      <button v-for="(label,i) in labels" :key="i" :aria-pressed="step===i" @click="step=i">{{ label }}</button>
    </div>
    <div aria-live="polite">
      <div class="pending">待解方程　<b>{{ pending[step] }}</b></div>
      <div class="images">
        <div v-for="(t,i) in row.images" :key="i" :class="{change: step>0 && rows[step-1].images[i]!==t}">
          <small>{{ names[i] }} 的像</small><strong>{{ render(t) }}</strong>
        </div>
      </div>
      <div>整项类型　<strong>{{ render(row.candidate) }}</strong></div>
    </div>
    <figcaption>依次选择每个新绑定。带下划线的类型在这一步发生了变化。留意 a 的像怎样跟着 b 和 c 改变。</figcaption>
  </figure>
</template>

<style scoped>
.unify{margin:24px 0;padding:16px;border:1px solid var(--vp-c-divider);border-radius:12px;font-size:15px}
[role=group],.images{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px}
button,.images div{border-radius:6px;background:var(--vp-c-bg-soft);padding:7px 2px;text-align:center}
button[aria-pressed=true]{color:var(--vp-button-brand-text);background:var(--vp-button-brand-bg)}
.pending,.images,figcaption{margin-top:12px}
.images{margin-bottom:14px}
strong{font:600 15px var(--vp-font-family-mono)}
small{display:block}
.change{box-shadow:inset 0 -3px var(--vp-c-brand-1);color:var(--vp-c-brand-1)}
figcaption,small{font-size:13px;line-height:1.65;color:var(--vp-c-text-2)}
@media(max-width:540px){[role=group],.images{grid-template-columns:1fr 1fr}.unify{padding:10px;font-size:14px}strong{font-size:14px}}
</style>
