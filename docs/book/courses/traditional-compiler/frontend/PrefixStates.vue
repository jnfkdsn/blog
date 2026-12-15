<script setup>
import { ref } from 'vue'
const step = ref(2)
const frames = [
  { prefix: '空串', set: [0, 1, 4], text: '沿两条 ε 边走，不读字符。此时还没有可以交付的词。' },
  { prefix: 'i', set: [2, 5], text: '上路等着 f，下路已能把 i 当作名字。' },
  { prefix: 'if', set: [3, 5], text: '两个接受点同时可达。若停在这里，关键字 if 优先。' },
  { prefix: 'ifx', set: [5], text: '3 没有读 x 的边。5 沿回边又到 5，整个 ifx 是名字。' }
]
</script>

<template>
  <div class="nfa" role="group" aria-label="查看 ifx 各个前缀可到达的状态">
    <div class="prefix">
      <button v-for="(frame,i) in frames" :key="i" :aria-pressed="step === i" @click="step=i">{{ frame.prefix }}</button>
    </div>
    <svg viewBox="0 0 354 198" role="img" aria-label="从 0 经空边可以到 1 和 4。从 1 依次读 i 和 f 到 2 和 3。从 4 读任意小写字母到 5，5 可以继续读小写字母回到自己。3 和 5 是接受点。">
      <defs>
        <marker id="nfa-head" markerWidth="7" markerHeight="7" orient="auto" refX="6" refY="3">
          <path d="M0,0 L6,3 L0,6 Z" fill="var(--vp-c-text-2)" />
        </marker>
      </defs>
      <g stroke="var(--vp-c-text-2)" fill="none" stroke-width="1.6" marker-end="url(#nfa-head)">
        <path d="M43 80 L89 45" stroke-dasharray="4 3"/>
        <path d="M43 103 L89 138" stroke-dasharray="4 3"/>
        <path d="M126 34 H181"/><path d="M220 34 H275"/>
        <path d="M126 149 H275"/><path d="M281 135 C238 78 351 78 308 135"/>
      </g>
      <g text-anchor="middle">
        <text x="53" y="51">ε</text><text x="52" y="136">ε</text>
        <text x="153" y="24">i</text><text x="247" y="24">f</text>
        <text x="200" y="137">a…z</text><text x="294" y="85">a…z</text>
        <text x="335" y="40">if</text><text x="335" y="155">id</text>
        <g v-for="([x,y],q) in [[28,91],[107,34],[201,34],[295,34],[107,149],[295,149]]"
           :key="q" :transform="'translate('+x+' '+y+')'" class="state" :class="{ live:frames[step].set.includes(q) }">
          <circle r="18" />
          <circle v-if="q===3||q===5" r="14" />
          <text y="6">{{ q }}</text>
        </g>
      </g>
    </svg>
    <div aria-live="polite"><b>可达状态　{{ frames[step].set.join('、') }}</b><div>{{ frames[step].text }}</div></div>
  </div>
</template>

<style scoped>
.nfa { margin: 22px 0; border: 1px solid var(--vp-c-divider); border-radius: 14px; padding: clamp(10px, 2vw, 18px); font-size: 15px; line-height: 1.7; }
.prefix { display: flex; justify-content: center; gap: 6px; }
button { border-radius: 8px; padding: 4px 12px; background: var(--vp-c-default-soft); font-size: 14px; min-height: 36px; }
button:hover { box-shadow: inset 0 0 0 1px var(--vp-c-brand-1); }
button[aria-pressed=true] { background: var(--vp-c-brand-1); color: var(--vp-c-bg); }
svg { display: block; margin: 14px auto 0; width: min(100%, 440px); fill: var(--vp-c-text-1); font: 17px var(--vp-font-family-mono); }
.state circle { fill: var(--vp-c-bg); stroke: var(--vp-c-text-2); stroke-width: 1.5; }
.live circle { fill: var(--vp-c-brand-1); stroke: var(--vp-c-brand-1); }
.live circle + circle { stroke: var(--vp-c-bg); }
.live text { fill: var(--vp-c-bg); font-weight: bold; }
.nfa div[aria-live] { min-height: 5.1em; }
</style>
