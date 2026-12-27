<script setup>
import { ref, computed } from 'vue'
const x=ref(100)
const old=computed(()=>Math.min(99,Math.max(-4,x.value)))
const current=computed(()=>Math.min(100,Math.max(-4,x.value)))
</script>

<template>
  <section class="bench">
    <div class="bar"><label>输入 {{x}}<input type="range" min="97" max="103" v-model.number="x"></label></div>
    <div class="flow">
     <div>旧规格 · 上界 99<br>限幅得 {{old}}<br>比较返回 1</div>
     <div>从新规格重新分析<br>限幅得 {{current}}<br>比较返回 <b>{{Number(current < 100)}}</b></div>
     <div>先替换再改上界<br>限幅得 {{current}}<br>常量仍是 <b>1</b></div>
    </div>
    <div class="result" aria-live="polite">{{current===100?'已特化版本漏掉了新规格要求的假值。':'本次返回相同。把输入调到 100 或更高。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
