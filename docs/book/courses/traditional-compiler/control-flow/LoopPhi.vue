<script setup>
import { computed, ref } from 'vue'

const n = ref(2)
const stale = ref(false)
const step = ref(0)
const frames = computed(() => {
  const rows = []
  let x = 10
  for (let i = 0; i <= n.value; i++) {
    rows.push({ block: 'H', i, x, incoming: i ? 'B' : 'A' })
    if (i === n.value) break
    const next = x + 1
    rows.push({ block: 'B', i, x, next })
    x = stale.value ? x : next
  }
  rows.push({ block: 'X', i: n.value, x })
  return rows
})
const here = computed(() => frames.value[step.value])
const note = computed(() => {
  const { block, i, x, next, incoming } = here.value
  if (block === 'X') return '从 H 退出，返回 x = ' + x + '。'
  if (block === 'B') return '算出 next = ' + next + '。回边传 (' + (i + 1) + ', ' +
    (stale.value ? x : next) + ')' + (stale.value ? '，刚算出的数没有传回去。' : '。')
  const test = i < n.value ? '成立，去 B。' : '不成立，去 X。'
  return '从 ' + incoming + ' 进入 H，接收 (' + i + ', ' + x + ')。' + i + ' < ' + n.value + ' ' + test
})
</script>

<template>
  <figure class="phi-loop">
    <div class="controls" role="group" aria-label="循环上界">
      <span>初值 10</span>
      <button v-for="k in [0,1,2]" :key="k" type="button" :aria-pressed="n === k"
              @click="n = k; step = 0">n = {{ k }}</button>
    </div>
    <div class="controls" role="group" aria-label="回边的第二个实参">
      <button v-for="v in [false,true]" :key="String(v)" type="button" :aria-pressed="stale === v"
              @click="stale = v">{{ v ? '传回 x' : '传回 next' }}</button>
    </div>
    <div class="panels">
      <div>
        <b>静态依赖 · 只画 x</b>
        <svg viewBox="0 0 310 239" role="img"
             :aria-label="stale ? '回边把 x 传给自己，next 无人使用' : '初值进入 φ，x 加一产生 next，next 再传给 φ'">
          <g :class="{ hot: here.incoming === 'A' }">
            <rect x="81" y="6" width="132" height="39" rx="8"/>
            <text x="147" y="31">A　初值 10</text>
            <path d="M147 45 V84 m-6 -8 6 8 6 -8"/>
          </g>
          <g :class="{ hot: here.block === 'H' }">
            <rect x="81" y="87" width="132" height="44" rx="8"/>
            <text x="147" y="115">H　x = φ</text>
          </g>
          <g :class="{ hot: here.block === 'B' }">
            <path d="M147 131 V178 m-6 -8 6 8 6 -8"/>
            <rect x="55" y="181" width="184" height="45" rx="8"/>
            <text x="147" y="209">B　next = x + 1</text>
          </g>
          <g :class="{ hot: here.incoming === 'B' }">
            <path :d="stale ? 'M185 87 V67 H287 V109 H216 m8 -6 -8 6 8 6' : 'M239 203 H287 V109 H216 m8 -6 -8 6 8 6'"/>
            <text x="251" :y="stale ? 55 : 146">回传</text>
            <text x="251" :y="stale ? 132 : 169">{{ stale ? 'x' : 'next' }}</text>
          </g>
          <g :class="{ hot: here.block === 'X' }">
            <path d="M81 109 H33 V141 m-6 -8 6 8 6 -8"/>
            <text x="33" y="163">返回</text>
          </g>
        </svg>
      </div>
      <div>
        <b>这次执行 · 按顺序展开</b>
        <div class="track" role="group" aria-label="选择一次执行中的时刻">
          <button v-for="(f,k) in frames" :key="k" type="button" :aria-pressed="step===k" @click="step=k">
            <span>{{ f.block === 'H' ? f.incoming + ' → H' : f.block }}</span>
            <span v-if="f.block === 'H'">i = {{ f.i }}　x = {{ f.x }}</span>
            <span v-else-if="f.block === 'B'">next = {{ f.x }} + 1 = {{ f.next }}</span>
            <span v-else>返回 {{ f.x }}</span>
          </button>
        </div>
      </div>
    </div>
    <div class="controls">
      <button type="button" :disabled="!step" @click="step--">上一步</button>
      <span>{{ step + 1 }} / {{ frames.length }}</span>
      <button type="button" :disabled="step === frames.length - 1" @click="step++">下一步</button>
    </div>
    <figcaption aria-live="polite">{{ note }}</figcaption>
  </figure>
</template>

<style scoped>
.phi-loop {
  --ink: #076457; --tint: #dff6ef;
  border-radius: 14px; background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider);
  margin: 1.5rem auto; padding: 14px 10px; font-size: 14px; line-height: 1.6;
}
:global(.dark .phi-loop) { --ink: #7adfc4; --tint: #123c38; }
.controls { display:flex; align-items:center; justify-content:center; flex-wrap:wrap; gap:6px; }
.controls + .controls { margin-top:7px; }
.controls span { margin:0 6px; font-variant-numeric:tabular-nums; }
button { border:1px solid var(--vp-c-divider); border-radius:7px; background:var(--vp-c-bg); padding:4px 10px; }
button[aria-pressed=true] { color:var(--ink); background:var(--tint); border-color:currentColor; font-weight:600; }
button:focus-visible { outline:2px solid var(--vp-c-brand-1); outline-offset:2px; }
button:disabled { opacity:.45; }
.panels { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(245px,100%),1fr)); gap:11px; margin:16px 0; }
b { display:block; text-align:center; }
svg { display:block; width:100%; max-width:310px; margin:5px auto 0; color:var(--vp-c-text-2); }
text { fill:currentColor; font:17px var(--vp-font-family-base); text-anchor:middle; }
path,rect { stroke:currentColor; stroke-width:1.4; fill:none; stroke-linejoin:round; stroke-linecap:round; }
rect { fill:var(--vp-c-bg); }
.hot { color:var(--ink); }
.hot rect { fill:var(--tint); stroke-width:2.2; }
.hot path { stroke-width:3; }
.hot text { font-weight:600; }
.track { display:grid; gap:5px; margin:9px auto 0; max-width:328px; }
.track button { font-variant-numeric:tabular-nums; display:grid; grid-template-columns:32% 68%; text-align:left; }
figcaption { margin-top:10px; text-align:center; min-height:3.2em; }
@media(max-width:400px) {
  .phi-loop { padding:12px 6px; }
  .controls button { padding:5px 7px; }
  .controls span { margin:0 2px; }
}
</style>
