<script setup>
import { computed, ref } from 'vue'
const messages = [['下雨了',3],['下雨',1],['下雪了',2],['大雨天',2]]
const prefix = ref('下雨')
const finished = ref(false)
const group = computed(() => messages.filter(([s]) => s.startsWith(prefix.value)))
const total = computed(() => group.value.reduce((n,[,k]) => n+k,0))
const hits = computed(() => finished.value ? group.value.find(([s]) => s===prefix.value)?.[1] ?? 0 : total.value)
const options = computed(() => {
  const next = new Map()
  for(const [s,n] of group.value) {
    const t=s[prefix.value.length] ?? '止'
    next.set(t,(next.get(t) ?? 0)+n)
  }
  return Array.from(next)
})
function choose(t) {
  if(t==='止') finished.value=true
  else prefix.value+=t
}
function back() {
  if(finished.value) finished.value=false
  else prefix.value=prefix.value.slice(0,-1)
}
</script>

<template>
  <figure class="mass">
    <div class="bar">
      <strong>{{ prefix || '从空前缀出发' }}{{ finished ? ' · 已结束' : '' }}</strong>
      <button type="button" @click="back" :disabled="!prefix && !finished">退一步</button>
      <button type="button" @click="prefix='';finished=false">从头选</button>
    </div>
    <div class="lines" aria-hidden="true">
      <div v-for="[s,n] in messages" :key="s" :class="{kept: finished ? s===prefix : s.startsWith(prefix)}">
        <span>{{s}}</span>
        <i v-for="j in n" :key="j" />
        <b>× {{n}}</b>
      </div>
    </div>
    <div class="meter" aria-hidden="true"><i v-for="n in 8" :key="n" :class="{lit:n<=hits}"/></div>
    <div aria-live="polite" class="result">
      {{ finished ? '全文恰好相符' : '符合前缀' }} <b>{{hits}} / 8</b>
    </div>
    <div v-if="!finished" class="actions">
      <span>下一项</span>
      <button type="button" v-for="[t,n] in options" :key="t" @click="choose(t)">{{t}}　{{n}} / {{total}}</button>
    </div>
    <figcaption>试着选「止」，再退一步选「了」。上面总从八条里数，按钮只在当前保留的短报里数。</figcaption>
  </figure>
</template>

<style scoped>
.mass{--accent:var(--vp-c-brand-1,#14655b);margin:1.5rem 0;padding:clamp(12px,3vw,22px);border:1px solid var(--vp-c-divider,#bbc9cc);border-radius:14px;color:var(--vp-c-text-1,inherit);font-size:15px;line-height:1.6;background:var(--vp-c-bg-soft,#f5f7f9);font-variant-numeric:tabular-nums}
.bar,.lines>div,.meter,.actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.bar strong{margin-right:auto;color:var(--accent);font-size:1.06rem}
.mass button{font:inherit;color:var(--accent);background:var(--vp-c-bg,#fff);border:1px solid var(--vp-c-divider,#bacac8);border-radius:8px;min-height:38px;padding:4px 10px;cursor:pointer}
.mass button:hover:not(:disabled){border-color:currentColor}
.mass button:disabled{opacity:.55;cursor:default}
.lines{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin:16px 0}
.lines>div{padding:8px 10px;border-radius:6px;border:1px dashed var(--vp-c-divider,#bbc9cc);color:var(--vp-c-text-2,#52667b)}
.lines>div.kept{color:var(--accent);background:var(--vp-c-brand-soft,#d9f1ec);border:1px solid currentColor}
.lines span{width:4em}
.lines b{margin-left:auto;font-size:.88rem}
.lines i{border-radius:50%;width:9px;height:9px;background:currentColor}
.meter{gap:4px}.meter i{flex:1;height:7px;border-radius:4px;background:var(--vp-c-divider,#ccd9dc)}.meter .lit{background:var(--accent)}
.result{margin:9px 0}.result b{color:var(--accent);margin-left:.5rem}
.actions span{font-size:.87rem;margin-right:3px}
.mass figcaption{margin-top:13px;color:var(--vp-c-text-2,#52667b);font-size:.86rem}
@media(max-width:540px){.lines{grid-template-columns:1fr}.mass button{padding:5px 8px;font-size:14px}}
</style>
