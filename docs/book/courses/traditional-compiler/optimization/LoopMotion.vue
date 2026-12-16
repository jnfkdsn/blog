<script setup>
import { ref } from 'vue'
const hoisted = ref(false)
const n = ref(5)
</script>
<template>
  <figure class="motion" aria-label="report 循环的前置块、回边和比较的位置">
    <div class="toggle">
      <button :aria-pressed="!hoisted" @click="hoisted=false">原来的循环</button>
      <button :aria-pressed="hoisted" @click="hoisted=true">外提比较</button>
    </div>
    <div class="panel">
      <svg viewBox="0 0 320 378" role="img" :aria-label="'A 进入 B1，条件不成立则到 B3 返回，成立则经 B2 的一个分支到达 B6，回到 B1。计算 flag 的位置为 '+(hoisted?'A':'B2')">
        <defs><marker id="loopHead" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L6 3L0 6Z" fill="currentColor"/></marker></defs>
        <rect class="region" x="3" y="83" width="225" height="288" rx="16"/>
        <g fill="none" stroke="currentColor" stroke-width="1.6" marker-end="url(#loopHead)">
          <path d="M127 65V96"/><path d="M127 148V178"/><path d="M196 122H238"/>
          <path d="M98 221L78 250"/><path d="M156 221L177 250"/>
          <path d="M78 291L98 318"/><path d="M177 291L156 318"/>
          <path d="M58 340H17V122H51" class="back"/>
        </g>
        <g class="labels">
          <text x="143" y="168">真</text><text x="215" y="115">假</text>
          <text x="70" y="238">真</text><text x="186" y="238">假</text>
          <text x="34" y="198">回</text><text x="34" y="215">边</text>
        </g>
        <g class="blocks">
          <rect x="39" y="5" width="176" height="60" :class="{here:hoisted}"/>
          <rect x="55" y="99" width="141" height="49"/>
          <rect x="241" y="99" width="75" height="49"/>
          <rect x="44" y="181" width="166" height="40" :class="{here:!hoisted}"/>
          <rect x="31" y="253" width="93" height="38"/>
          <rect x="140" y="253" width="75" height="38"/>
          <rect x="58" y="321" width="138" height="41"/>
        </g>
        <g class="names">
          <text x="127" y="23">A · 前置块</text>
          <text x="127" y="40">初值 0</text>
          <text v-if="hoisted" x="127" y="56" class="flag">flag = limit &lt; x</text>
          <text x="126" y="117">B1 · i = φ(0, next)</text>
          <text x="126" y="136">i &lt; n ?</text>
          <text x="278" y="117">B3</text><text x="278" y="136">返回 i</text>
          <text v-if="!hoisted" x="127" y="197" class="flag">flag = limit &lt; x</text>
          <text x="127" :y="hoisted?206:215">B2 · 按 flag 分支</text>
          <text x="78" y="268">B4</text><text x="78" y="284">outside(i)</text>
          <text x="178" y="268">B5</text><text x="178" y="284">跳转</text>
          <text x="127" y="346">B6 · next = i + 1</text>
        </g>
      </svg>
      <figcaption aria-live="polite">
        <strong>循环体执行次数</strong>
        <div class="toggle"><button v-for="v in [0,1,5]" :key="v" :aria-pressed="n===v" @click="n=v">{{ v }}</button></div>
        <div>检查 i &lt; n 共 {{ n+1 }} 次。</div>
        <div>在 {{ hoisted?'A':'B2' }} 比较 limit 和 x 共 <b>{{ hoisted?1:n }} 次</b>。</div>
        <div class="note">{{ n===0 ? '从 B1 直接到 B3，跳过 B2。' : '走 '+n+' 次回边后，B1 还要检查一次退出条件。' }}</div>
      </figcaption>
    </div>
  </figure>
</template>
<style scoped>
.motion{padding:12px;margin:1.5rem 0;border:1px solid var(--vp-c-divider);border-radius:14px;font-size:14px;line-height:1.7}
.toggle{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-bottom:12px}
button{color:var(--vp-c-text-2);border:1px solid var(--vp-c-divider);padding:4px 10px;border-radius:7px;min-width:34px;font-weight:600}
button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
button[aria-pressed=true],.region{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft);fill:var(--vp-c-brand-soft)}
button[aria-pressed=true]{border-color:currentColor}
.panel{display:grid;align-items:center;gap:12px}
svg{width:100%;max-width:360px;margin:auto;color:var(--vp-c-text-2)}
text{text-anchor:middle;fill:currentColor;font-size:14px}
.blocks rect{rx:7;stroke:currentColor;fill:var(--vp-c-bg)}
.names{color:var(--vp-c-text-1)}.flag,.note,b{color:var(--vp-c-brand-1);font-weight:600}
.blocks .here,.back{stroke:var(--vp-c-brand-1);stroke-width:2.1}
figcaption .toggle{justify-content:start;margin-top:6px}
.note{margin-top:8px;color:var(--vp-c-text-2);font-weight:400}
@media(min-width:680px){.panel{grid-template-columns:1.45fr 1fr}}
</style>
