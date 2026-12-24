<script setup>
import { ref, computed } from 'vue'
const extended=ref(false), p=ref(4), n=ref(8)
const leaves=[[8,1],[4,4],[8,4]]
function origin(cols,bias){
  return leaves.slice(0,extended.value?3:2).findIndex(([x,y])=>x===cols&&y===bias)
}
const where=computed(()=>origin(n.value,p.value))
const valid=computed(()=>p.value===1||p.value===n.value)
</script>
<template>
  <figure class="join">
    <label><input v-model="extended" type="checkbox"> 也允许 s = 2（版本乙）</label>
    <p>区间始终为 N ∈ [4, 8]，P ∈ [1, 4]</p>
    <div class="grid">
      <b>N＼P</b><b v-for="a in [1,2,3,4]" :key="a">{{a}}</b>
      <template v-for="v in [4,5,6,7,8]" :key="v">
        <b>{{v}}</b>
        <button v-for="a in [1,2,3,4]" :key="a"
          :class="{reachable:origin(v,a)>=0, bad:origin(v,a)===2}"
          :aria-label="'偏置 '+a+' 列数 '+v" :aria-pressed="p===a&&n===v" @click="p=a;n=v">
          {{origin(v,a)>=0?'s='+origin(v,a):'·'}}
        </button>
      </template>
    </div>
    <p>点表示只在区间组合中出现，带 s 的格子确实可达。</p>
    <figcaption aria-live="polite">
      <b>({{n}}, {{p}})　{{valid?'能广播':'不能广播'}}</b>
      <div>{{where>=0?'s = '+where+' 时到达':'没有模式能产生这一对长度'}}</div>
    </figcaption>
  </figure>
</template>
<style scoped>
.join { --ink:#076a5f; --tile:#d1eee7; text-align:center;padding:14px 8px;background:var(--vp-c-bg-soft);margin:24px 0;border-radius:12px;font-size:14px }
:global(.dark .join) {--ink:#a1eade;--tile:#10463e}
label {display:flex;align-items:center;justify-content:center;gap:8px;cursor:pointer;min-height:36px}
input {appearance:auto;width:16px;height:16px;accent-color:var(--ink)}
.join p {font-size:13px;margin:8px auto;line-height:1.6;color:var(--vp-c-text-2)}
.grid { display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin:0 auto;max-width:355px;line-height:36px }
button { border-radius:6px;background:var(--vp-c-bg);border:1px solid var(--vp-c-divider);font-size:13px }
.reachable {background:var(--tile);color:var(--ink);font-weight:600}
.bad {color:var(--vp-c-danger-1);background:var(--vp-c-danger-soft)}
button[aria-pressed=true]{outline:2px solid var(--vp-c-text-1);outline-offset:1px}
button:focus-visible{box-shadow:inset 0 0 0 2px var(--vp-c-brand-1)}
figcaption {background:var(--vp-c-bg);padding:9px 5px;border-radius:9px;line-height:1.7}
@media(max-width:370px){.grid {font-size:12px;gap:5px} button{font-size:12px}}
</style>
