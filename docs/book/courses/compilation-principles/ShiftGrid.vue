<script setup>
import { ref, computed } from 'vue'
const B=2**24
const offsets=[-3,-2,-1,0,2,4,6,8]
const index=ref(3)
const c=computed(()=>B+offsets[index.value])
const a=computed(()=>[0,1].map(x=>Math.fround(x+c.value)))
const y=computed(()=>a.value.map(x=>x-Math.max(...a.value)))
</script>
<template>
  <figure class="shift">
    <label>偏移 c = {{c}}<input v-model.number="index" type="range" min="0" max="7" :aria-valuetext="String(c)" aria-label="FP32 偏移量"></label>
    <div class="pick">
      <button v-for="v in [-1,0,2]" :key="v" :aria-pressed="offsets[index]===v" @click="index=offsets.indexOf(v)">{{v===-1?'B − 1':v===0?'B':'B + 2'}}</button>
    </div>
    <div class="calc" aria-live="polite">
      <span></span><b>x = 0</b><b>x = 1</b>
      <span>精确和</span><span>{{c}}</span><span>{{c+1}}</span>
      <span>FP32</span><strong v-for="(v,k) in a" :key="k" :class="{loss:v!==c+k}">{{v}}</strong>
      <span>减最大值</span><span v-for="(v,k) in y" :key="'y'+k">{{v}}</span>
      <span>删去偏移</span><span>−1</span><span>0</span>
    </div>
    <figcaption aria-live="polite">原程序 [{{y.join(', ')}}]，{{y[0]===-1?'本次相等':'与改写后不同'}}。</figcaption>
    <small>下划线表示舍入改变了精确和。<span style="white-space:nowrap">B = 16 777 216。</span></small>
  </figure>
</template>
<style scoped>
.shift { --ink:#076d61; --tile:#d3eee9; background:var(--vp-c-bg-soft);border-radius:12px; text-align:center; padding:16px 9px; margin:22px 0; font-size:14px;font-variant-numeric:tabular-nums }
:global(.dark .shift) { --ink:#9cebd9;--tile:#12433f }
.pick,label { display:flex;justify-content:center;align-items:center;flex-wrap:wrap;gap:7px }
input {appearance:auto;accent-color:var(--ink);width:clamp(106px,34%,180px)}
button {border-radius:6px;background:var(--vp-c-bg);border:1px solid var(--vp-c-divider);padding:6px 12px;min-width:60px;min-height:38px}
button[aria-pressed=true] { color:var(--ink);border-color:var(--ink);background:var(--tile);font-weight:600 }
button:focus-visible {outline:2px solid var(--vp-c-brand-1)}
.pick {margin:12px 0}
.calc {display:grid;grid-template-columns:.85fr 1fr 1fr;gap:3px;max-width:420px;margin:0 auto}
.calc > * {line-height:32px;background:var(--vp-c-bg);border-radius:4px}
.calc .loss {color:var(--vp-c-danger-1);text-decoration:underline;text-underline-offset:3px}
figcaption {color:var(--ink);font-weight:600;margin:11px auto 4px}
small {display:block;line-height:1.55;font-size:12px;color:var(--vp-c-text-2)}
@media(max-width:400px){.calc {font-size:13px}}
</style>
