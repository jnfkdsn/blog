<script setup>
import { ref, computed } from 'vue'
import rows from '../../../../../examples/programming-languages/semantics/results/scopes.json'
const input = ref('x')
const mode = ref('lexical')
const lexical = computed(()=>mode.value==='lexical')
const row = computed(()=>rows[mode.value+'-'+input.value])
</script>
<template>
  <figure class="scope">
    <div class="controls" role="group" aria-label="传入的实参">
      <span>调用</span>
      <button v-for="a in ['1','x']" :key="a" type="button" :aria-pressed="input===a" @click="input=a">f({{ a }})</button>
    </div>
    <div class="controls" role="group" aria-label="函数体采用的作用域">
      <span>查找</span>
      <button type="button" :aria-pressed="lexical" @click="mode='lexical'">词法作用域</button>
      <button type="button" :aria-pressed="!lexical" @click="mode='dynamic'">动态作用域</button>
    </div>
    <div aria-live="polite">
      <div class="pair">
        <div :class="{chosen:lexical}">定义 f 时<b>x ↦ {{ row.defined }}</b></div>
        <div :class="{chosen:!lexical}">调用 f 时<b>x ↦ {{ row.caller }}</b></div>
      </div>
      <div class="row"><span>实参 {{ input }}</span><span>→</span><span>{{ input==='1' ? '字面量' : '调用处的 x' }}</span><b>y = {{ row.y }}</b></div>
      <div class="row"><span>体内 x</span><span>→</span><span>{{ lexical ? '定义处的 x' : '调用处的 x' }}</span><b>x = {{ row.x }}</b></div>
      <div class="answer">x + y = {{ row.x }} + {{ row.y }} = {{ row.result }}</div>
    </div>
    <figcaption>高亮的是函数体查找自由名字时采用的环境。两种规则都在调用处求实参。</figcaption>
  </figure>
</template>
<style scoped>
.scope{font-size:14px;padding:14px;border:1px solid var(--vp-c-divider);border-radius:12px;margin:1.3rem 0;line-height:1.55}
.controls{display:flex;gap:7px;align-items:center;margin-bottom:8px;flex-wrap:wrap}
.controls span,figcaption{color:var(--vp-c-text-2)}
button{font:inherit;padding:5px 8px;background:var(--vp-c-bg-soft);border-radius:6px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:16px 0 12px}
.pair div{text-align:center;border:1px solid var(--vp-c-divider);border-radius:8px;padding:10px}
.pair b{display:block;font-size:16px;margin-top:3px}
.chosen,button[aria-pressed=true]{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.row{display:grid;grid-template-columns:4em 1.2em 1fr auto;gap:5px;padding:8px 0;border-bottom:1px solid var(--vp-c-divider)}
.answer{font:600 16px/1.5 var(--vp-font-family-mono);text-align:center;margin:14px 0}
@media(max-width:370px){.scope{padding:10px}.controls{gap:4px}.row{font-size:13px}}
</style>
