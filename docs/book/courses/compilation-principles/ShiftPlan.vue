<script setup>
import { computed, ref } from 'vue'

// A fixed x interval [0, 1]. All three ranges of c are inside [-B, B],
// so the only remaining arithmetic check in allows_elision is 1 + hi <= B.
const B = 2 ** 24
const ranges = [
  { label: '仅 3', lo: 3, hi: 3 },
  { label: '[0, B − 1]', lo: 0, hi: B - 1 },
  { label: '[0, B]', lo: 0, hi: B },
]
const choice = ref(0)
const expose = ref(false)
const range = computed(() => ranges[choice.value])
const upper = computed(() => 1 + range.value.hi)
const exact = computed(() => upper.value <= B)
const omit = computed(() => exact.value && !expose.value)
const code = computed(() => omit.value
  ? 'return fl(x − max(x))'
  : 't = fl(x + c)\ny = fl(t − max(t))\nreturn ' + (expose.value ? 'y, t' : 'y'))

function call(c) {
  if (c < range.value.lo || c > range.value.hi) return '超出约定，拒绝调用'
  const x = [0, 1]
  const scores = omit.value ? x : x.map(v => Math.fround(v + c))
  const y = scores.map(v => Math.fround(v - Math.max(...scores)))
  const t = scores.map(v => v === B ? 'B' : v)
  return expose.value ? '([' + y.join(', ') + '], [' + t.join(', ') + '])' : '[' + y.join(', ') + ']'
}
</script>

<template>
  <figure class="shift-plan">
    <div class="given">每个分数取 0 或 1，B = 16 777 216</div>
    <div class="pick" role="group" aria-label="程序接受的整数偏移范围">
      <b>偏移 c</b>
      <button v-for="(r, k) in ranges" :key="r.label" type="button"
              :aria-pressed="choice === k" @click="choice = k">{{ r.label }}</button>
    </div>
    <label><input type="checkbox" v-model="expose">还要返回原始分数 t</label>
    <div aria-live="polite">
      <div class="proof">
        <div>精确和的范围 <b>[{{ range.lo }}, {{ upper }}]</b></div>
        <div class="bound">{{ exact ? '上界不超过 B，加法精确' : '上界为 B + 1，无法保证加法精确' }}</div>
      </div>
      <div class="program" :class="{omit}">
        <strong>{{ omit ? '省去加法' : '保留加法' }}</strong>
        <span v-if="expose">返回 t 需要加法的结果</span>
        <div class="listing">{{ code }}</div>
      </div>
      <figcaption>
        <b>用 x = [0, 1] 调用选中的程序</b>
        <div v-for="c in [3, B]" :key="c" class="result">
          <span>c = {{ c === B ? 'B' : c }}</span><span>{{ call(c) }}</span>
        </div>
      </figcaption>
    </div>
  </figure>
</template>

<style scoped>
.shift-plan { --ink:#076a5f; --tile:#d1eee7; padding:16px; margin:22px 0; border-radius:12px;
  background:var(--vp-c-bg-soft); font-size:14px; font-variant-numeric:tabular-nums; line-height:1.65 }
:global(.dark .shift-plan) { --ink:#a1eade; --tile:#10463e }
.given,.bound {font-size:13px; color:var(--vp-c-text-2)}
.pick,label {display:flex; gap:8px; align-items:center; flex-wrap:wrap}
.pick {margin:10px 0 2px}
button {padding:6px 12px; min-height:38px; border-radius:6px; background:var(--vp-c-bg); border:1px solid var(--vp-c-divider)}
button[aria-pressed=true] {background:var(--tile); color:var(--ink); border-color:var(--ink); font-weight:600}
button:focus-visible {outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
label {min-height:38px;cursor:pointer}
input {width:16px;height:16px;appearance:auto;accent-color:var(--ink)}
.proof,.program {padding:10px 14px;background:var(--vp-c-bg);border-radius:7px}
.proof b,.listing {font-family:var(--vp-font-family-mono);font-size:13px}
.program {position:relative;border-left:3px solid var(--vp-c-text-2);margin:16px 0 12px}
.program::before {content:'↓';position:absolute;top:-21px;left:12px;color:var(--vp-c-text-2)}
.omit {border-left-color:var(--ink)}
.omit strong {color:var(--ink)}
.program span {font-size:13px;margin-left:10px}
.listing {white-space:pre-wrap;margin-top:4px;min-height:4.95em;display:flex;align-items:center}
.result {display:grid;grid-template-columns:62px auto;border-top:1px solid var(--vp-c-divider);margin-top:5px;padding-top:5px}
@media(max-width:460px){
  .shift-plan {padding:12px;font-size:13px}
  .pick b {width:100%}
  button {padding:5px 10px}
  .proof,.program {padding:9px 10px}
}
</style>
