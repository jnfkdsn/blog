<script setup>
import { computed, ref } from 'vue'
const requests = ['y', 'y, t', 'y, m']
const steps = ['原图', '替换出口', '查 y', '查 m', '查 t']
const request = ref(0)
const step = ref(1)
const defs = { t: '加法', m: '最大值', y: '减法' }
const state = computed(() => {
  const readers = { t: ['m', 'y'], m: ['y'], y: [] }
  const returned = requests[request.value].split(', ')
  if (step.value > 0) returned[0] = '新差值'
  for (const v of returned) readers[v]?.push('返回')
  const removed = []
  let reason = step.value ? '返回不再读 y。旧减法本身仍在读取 t 和 m。' : '每行列出直接使用这个旧定义的节点。'
  for (const name of ['y', 'm', 't'].slice(0, Math.max(0, step.value - 1))) {
    if (readers[name].length) {
      reason = readers[name][0] === '返回' ? '保留 ' + name + '，调用者还要这个值。'
        : '保留 t，旧最大值 m 还在读它。'
    } else {
      removed.push(name)
      for (const k of Object.keys(defs)) readers[k] = readers[k].filter(r => r !== name)
      reason = '删除 ' + name + '，图中已没有节点使用它。'
    }
  }
  return { readers, returned, removed, reason }
})
</script>

<template>
  <figure class="use-rewrite">
    <div class="choice" role="group" aria-label="源程序返回项">
      <strong>源程序返回</strong>
      <button v-for="(r, i) in requests" :key="r" type="button" :aria-pressed="request === i"
              @click="request = i">{{ r }}</button>
    </div>
    <div class="steps" role="group" aria-label="图改写步骤">
      <button v-for="(s, i) in steps" :key="s" type="button" :aria-pressed="step === i"
              @click="step = i">{{ s }}</button>
    </div>
    <div aria-live="polite">
      <div class="row header"><span>旧定义</span><span>当前使用者</span></div>
      <div v-for="(label, key) in defs" :key="key" class="row def"
           :class="{gone: state.removed.includes(key), current: ['y','m','t'][step-2] === key}">
        <span>{{ key }} · {{ label }}</span>
        <span v-if="state.removed.includes(key)">已删除</span>
        <span v-else-if="!state.readers[key].length">无</span>
        <span v-else><b v-for="r in state.readers[key]" :key="r">{{ r }}</b></span>
      </div>
      <div class="output">现在返回 {{ state.returned.join(', ') }}</div>
      <figcaption>{{ state.reason }}</figcaption>
    </div>
  </figure>
</template>

<style scoped>
.use-rewrite { --tint:#d9f3ea; --strong:#006655; font-size:14px; line-height:1.7;
 padding:16px; margin:22px 0; border-radius:12px; background:var(--vp-c-bg-soft) }
:global(.dark .use-rewrite){--tint:#14443d;--strong:#86edd7}
.choice,.steps{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.choice strong {margin-right:6px}
.steps{margin:14px 0 10px}
button{padding:5px 12px;min-height:36px;background:var(--vp-c-bg);border-radius:6px;
 border:1px solid var(--vp-c-divider);font-size:14px}
button[aria-pressed=true]{color:var(--strong);background:var(--tint);border-color:currentColor}
button:focus-visible {outline:2px solid var(--strong);outline-offset:2px}
.row {display:grid;grid-template-columns:40% 1fr;align-items:center;padding:5px 10px}
.header,.gone{color:var(--vp-c-text-2)}
.def {min-height:43px;border-top:1px solid var(--vp-c-divider);background:var(--vp-c-bg)}
.current {box-shadow:inset 3px 0 0 var(--strong)}
.gone span:first-child{text-decoration:line-through}
b{padding:2px 8px;border-radius:5px;color:var(--strong);background:var(--tint);margin-right:4px}
.output {margin-top:12px;font-weight:600}
figcaption{min-height:3.4em;margin-top:4px}
@media(max-width:520px){
 .use-rewrite{padding:12px;font-size:13px}
 .steps{gap:4px;display:grid;grid-template-columns:1fr 1.75fr 1fr 1fr 1fr}
 button{padding:4px 6px;font-size:13px}
 .steps button{padding-inline:0}
 .row{padding:5px 7px}
 b{padding:2px 6px}
}
</style>
