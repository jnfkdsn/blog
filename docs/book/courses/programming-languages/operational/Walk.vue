<script setup>
import { computed, ref } from 'vue'
import walks from '../../../../../examples/programming-languages/semantics/results/walk.json'
const names = { sum: '得到值', stuck: '卡住', error: '报错', loop: '无限运行' }
const key = ref('sum')
const at = ref(0)
const w = computed(() => walks[key.value])
const row = computed(() => w.value.frames[at.value])
const last = computed(() => at.value === w.value.frames.length - 1)
const note = computed(() => {
  if (last.value) return {
    value:'整个表达式已是值，没有下一步。',
    stuck:'两个输入都已是值，整数加法规则却不接受 true。右侧的 3 + 4 还轮不到。',
    error:'fail 已到最外层。语言规定这就是失败的终点。',
    cycle:'替换后仍是完全相同的表达式。每一步都能走，却走不出这里。'
  }[w.value.state]
  if (key.value === 'error') return '把错误向外传一层。'
  if (at.value === 0) return '条件已是布尔值。选中一支，另一支连同条件一起消失。'
  return '只把选中的两个整数相加，方框外照原样保留。'
})
function choose(k) {
  at.value = 0
  key.value = k
}
</script>

<template>
  <figure class="walk">
    <div class="tabs" role="group" aria-label="选择表达式">
      <button v-for="(label,k) in names" type="button" :key="k" @click="choose(k)" :aria-pressed="key===k">{{ label }}</button>
    </div>
    <div aria-live="polite" class="board">
      <div class="label">整个表达式</div>
      <div class="term"><samp>{{ row.context.split('□')[0] }}<mark>{{ row.focus }}</mark>{{ row.context.split('□')[1] }}</samp></div>
      <div class="rows"><span>上下文</span><samp>{{ row.context }}</samp></div>
      <div class="rows"><span>选中处</span><samp>{{ row.focus }}</samp></div>
      <div class="rows"><span>换成</span><samp>{{ row.result ?? '没有可用规则' }}</samp></div>
      <div class="note">{{ note }}</div>
    </div>
    <div class="controls">
      <button type="button" @click="at--" :disabled="!at">上一步</button>
      <span>已走 {{ at }} 步</span>
      <button type="button" @click="at++" :disabled="last">下一步</button>
    </div>
    <figcaption v-if="last && key==='loop'">图停在首次自循环，程序仍可继续归约。</figcaption>
  </figure>
</template>

<style scoped>
.walk{margin:1.5rem 0;padding:14px;border-radius:14px;border:1px solid var(--vp-c-divider);font-size:14px;line-height:1.6}
.tabs,.controls{display:flex;align-items:center;flex-wrap:wrap;gap:6px}
.controls{justify-content:space-between}
button{font:inherit;background:var(--vp-c-bg-soft);border-radius:7px;padding:6px 9px;border:1px solid var(--vp-c-divider)}
button:disabled{opacity:.46;cursor:default}
button[aria-pressed=true],mark{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
mark{font-weight:700}
.label,.rows span,figcaption{color:var(--vp-c-text-2)}
.label,figcaption{margin-top:14px}
.term{padding:10px 0 14px;line-height:1.9}
.rows{display:grid;grid-template-columns:4.5em 1fr;gap:4px;padding:7px 0;border-top:1px solid var(--vp-c-divider)}
samp{font:14px/1.7 var(--vp-font-family-mono);overflow-wrap:anywhere}
.note{padding:10px 0 12px;min-height:4.5em}
@media(max-width:420px){.tabs{display:grid;grid-template-columns:1fr 1fr}.rows{grid-template-columns:3.5em 1fr}}
</style>
