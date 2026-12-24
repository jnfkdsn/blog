<script setup>
import { ref, computed } from 'vue'
const lengths=[0,1,2,4,8]
const target=ref(8), fixed=ref(false)
function width(n,p) {
  if(n===p||p===1)return n
  if(n===1&&!fixed.value)return p
  return null
}
const pairs=computed(()=>lengths.flatMap(n=>lengths.filter(p=>width(n,p)===target.value).map(p=>'('+n+', '+p+')')))
</script>
<template>
  <figure class="broadcast">
    <div class="pick" role="group" aria-label="指定输出长度">
      <button v-for="h in [8,1,0]" :key="h" :aria-pressed="target===h" @click="target=h">H = {{h}}</button>
    </div>
    <label><input v-model="fixed" type="checkbox"> 只允许偏置扩展</label>
    <p>行号为乘积宽度 N，列号为偏置长度 P</p>
    <div class="grid" role="table" aria-label="广播结果长度">
      <div role="row"><b role="columnheader">N＼P</b><b v-for="p in lengths" :key="p" role="columnheader">{{p}}</b></div>
      <div v-for="n in lengths" :key="n" role="row">
        <b role="rowheader">{{n}}</b>
        <span v-for="p in lengths" :key="p" role="cell" :class="{hit:width(n,p)===target,invalid:width(n,p)===null}">
          {{width(n,p)??'×'}}
        </span>
      </div>
    </div>
    <p>× 表示不兼容，方框标出满足条件的输入。</p>
    <figcaption aria-live="polite">H = {{target}} 时，(N, P) 可以是<br><strong>{{ pairs.join('　') }}</strong></figcaption>
  </figure>
</template>
<style scoped>
.broadcast { --mark:#096059;--tile:#cef0e6; padding:14px 9px; text-align:center; border-radius:12px; background:var(--vp-c-bg-soft); margin:24px 0; font-size:14px }
:global(.dark .broadcast){--mark:#91efdc;--tile:#104941}
.pick,label {display:flex;align-items:center;justify-content:center;gap:7px;min-height:39px}
input {appearance:auto;accent-color:var(--mark);height:16px;width:16px}
label {cursor:pointer;margin-top:4px}
button,span { background:var(--vp-c-bg);border-radius:6px;border:1px solid var(--vp-c-divider) }
button { padding:5px 10px;min-height:38px }
button[aria-pressed=true],.hit { background:var(--tile);border-color:var(--mark);color:var(--mark);font-weight:700 }
button:focus-visible { outline:2px solid var(--vp-c-brand-1) }
.grid {max-width:340px; margin:0 auto}
.grid div {display:grid;grid-template-columns:repeat(6,1fr);gap:4px;line-height:33px;margin:4px 0}
.invalid,.broadcast p {color:var(--vp-c-text-2);font-size:13px}
.invalid { background:transparent }
.broadcast p {line-height:1.55;margin:6px 0 10px}
figcaption { line-height:1.65; padding:6px; background:var(--vp-c-bg);border-radius:8px }
figcaption strong {color:var(--mark);font-size:16px}
</style>
