<script setup>
import { computed, ref } from 'vue'
const x=ref(0)
const y=ref(1)
const ok=(a,b)=>a===b||a===1||b===1
const result=(a,b)=>a===1?b:a
function pick(a,b){x.value=a;y.value=b}
</script>

<template>
<section class="bench" aria-label="广播尺寸选择表">
  <strong>行取 m，列取 n</strong>
  <small>格中给出输出尺寸。× 表示不能广播，点击一格查看条件。</small>
  <div class="matrix">
    <span></span><b v-for="b in 4" :key="b">{{b-1}}</b>
    <template v-for="a in 4" :key="'r'+a">
      <b>{{a-1}}</b>
      <button v-for="b in 4" :key="b" @click="pick(a-1,b-1)" :aria-label="'选择 '+(a-1)+' 和 '+(b-1)" :aria-pressed="x===a-1 && y===b-1">{{ok(a-1,b-1)?result(a-1,b-1):'×'}}</button>
    </template>
  </div>
  <div class="result" aria-live="polite">m = {{x}}，n = {{y}}。{{x===y?'两边相同。':x===1?'第一边为 1，取第二边的长度。':y===1?'第二边为 1，取第一边的长度。':'不等长且都不为 1。'}}<br>谓词返回 {{Number(ok(x,y))}}，{{ok(x,y)?'输出大小为 '+result(x,y)+'。':'不能假设后面的广播有定义。'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.matrix{display:grid;grid-template-columns:1.3em repeat(4,minmax(0,1fr));gap:.4rem;align-items:center;text-align:center;max-width:19rem;margin:1em auto}
.matrix button{justify-content:center}.matrix button[aria-pressed=true]{background:var(--vp-c-brand-soft);font-weight:bold}
</style>
