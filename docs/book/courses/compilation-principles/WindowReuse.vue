<script setup>
import {computed, ref} from 'vue'
const width=ref(2)
const reuse=ref(false)
const groups=computed(()=>{
  const rows=[]
  for(let a=0;a<5;a+=width.value) rows.push({a,b:Math.min(5,a+width.value)})
  return rows
})
const calls=computed(()=>5+(reuse.value?1:groups.value.length))
</script>
<template>
  <figure class="window-reuse">
    <div class="bar" role="group" aria-label="输出组宽">
      <span>每组输出</span>
      <button type="button" v-for="v in [1,2,5]" :key="v" :aria-pressed="v===width" @click="width=v">{{v}}</button>
    </div>
    <label><input type="checkbox" v-model="reuse"> 从上一组接过边界值</label>
    <div class="legend">每行对应一个输出组。格中标出这一组需要的平方值。</div>
    <div class="group key"><span>输出</span><span v-for="i in 6" :key="i">p{{i-1}}</span></div>
    <div class="group" v-for="({a,b},q) in groups" :key="a">
      <span>{{b-a===1?'z'+a:'z'+a+'…'+(b-1)}}</span>
      <span v-for="j in 6" :key="j" :class="{value:a<=j-1 && j-1<=b, extra:q>0&&j-1===a&&!reuse, old:q>0&&j-1===a&&reuse}">
        {{ a<=j-1 && j-1<=b ? (q>0 && j-1===a ? (reuse?'接':'重'):'')+String(j*j) : '·' }}
      </span>
    </div>
    <figcaption aria-live="polite">
      <strong>求值 {{calls}} 次</strong>
      <span v-if="groups.length===1">整行一次准备，六个位置各算一次。</span>
      <span v-else-if="reuse">“接”表示沿用前一组最后的值，省去 {{groups.length-1}} 次平方。</span>
      <span v-else>“重”表示重新计算，共多算 {{groups.length-1}} 次。</span>
    </figcaption>
  </figure>
</template>
<style scoped>
.window-reuse{--ink:#096559;--fill:#d8f2eb;--warn:#a04800;--warm:#ffead4;background:var(--vp-c-bg-soft);border-radius:13px;margin:24px 0;padding:16px;font-size:14px;font-variant-numeric:tabular-nums;line-height:1.7}
:global(.dark .window-reuse){--ink:#95e8d6;--fill:#13403a;--warn:#ffc488;--warm:#452b14}
.bar,label{display:flex;align-items:center;gap:10px;margin-bottom:10px}
button{border-radius:8px;border:1px solid var(--vp-c-divider);background:var(--vp-c-bg);padding:4px 16px;min-height:36px}
button[aria-pressed=true]{color:var(--ink);border-color:currentColor;background:var(--fill);font-weight:bold}
button:focus-visible{outline:2px solid var(--ink)}
input{appearance:auto;width:17px;height:17px;accent-color:var(--ink)}
.group{display:grid;grid-template-columns:54px repeat(6,1fr);gap:4px;text-align:center;margin:5px 0;align-items:center}
.group span{padding:5px 0;border-radius:6px}
.legend,.key{font-size:13px;color:var(--vp-c-text-2)}
.value{background:var(--vp-c-bg);font-weight:600}
.extra{background:var(--warm);color:var(--warn)}
.old{background:var(--fill);color:var(--ink)}
figcaption{margin-top:14px}strong{color:var(--ink);display:block;font-size:16px}
@media(max-width:500px){.window-reuse{padding:10px;font-size:13px}.group{grid-template-columns:41px repeat(6,1fr);gap:2px;font-size:clamp(11px,3.3vw,13px)}}
</style>
