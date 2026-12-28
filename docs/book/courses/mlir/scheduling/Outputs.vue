<script setup>
import { computed, ref } from 'vue'
const both=ref(true), plan=ref(1)
const names=['完整 C 供各块读取','各块重算自己的 C','每块算一次并写回所需结果']
const n=computed(()=>both.value&&plan.value===1?120:60)
</script>

<template>
  <section class="bench" aria-label="调用者能否再读 C">
    <strong>调用者能否再读 C</strong>
    <div class="bar"><label><input type="checkbox" v-model="both">返回 C 和 Z</label></div>
    <div class="bar"><button v-for="(name,i) in names" :key="name" :aria-pressed="i===plan" @click="plan=i">{{name}}</button></div>
    <small>每行是 60 次乘法。一整行对应矩阵的 15 项输出。</small>
    <div v-if="plan===0||both&&plan===1" class="strips"><span>循环外 60</span></div>
    <div v-if="plan!==0" class="strips"><span v-for="v in [24,16,12,8]" :key="v" :style="{flex:v}">{{v}}</span></div>
    <div class="result" aria-live="polite">{{both?'C 与 Z':'仅 Z'}}，乘法 <b>{{n}}</b> 次。{{plan===0?'先保存整份 C。':both&&plan===1?'用于返回的 C 没有替局部块省掉计算。':both?'一块 C 有两个去向。':'局部 C 交给 Z 后无需保留。'}}</div>
  </section>
</template>

<style scoped>
@import './board.css';
.strips{display:flex;gap:3px;margin:.45rem 0}.strips span{flex:1;background:var(--vp-c-brand-soft);text-align:center;border:1px solid var(--tone);border-radius:5px;padding:.25rem 0}
</style>
