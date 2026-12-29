<script setup>
import {computed,ref} from 'vue'
const u=ref(99), t=ref(101)
const observed=computed(()=>u.value<100&&t.value===100)
const possible=computed(()=>u.value<100&&t.value>=100)
const truth=computed(()=>u.value<t.value)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="受限的使用者能从 below 得出什么">
    <div class="bar">上界 u <button v-for="n in [97,98,99,100,101]" :key="n" :aria-pressed="u===n" @click="u=n">{{n}}</button></div>
    <div class="bar">阈值 t <button v-for="n in [99,100,101]" :key="n" :aria-pressed="t===n" @click="t=n">{{n}}</button></div>
    <small>高亮格是仅凭左侧抽象值无法排除的上界。每格写的是相应程序能否保证 y &lt; t。</small>
    <div class="cells" style="--n:5">
     <span v-for="b in [97,98,99,100,101]" :key="b" :class="{on:(b<100)===(u<100)}">{{b}}<small>{{b<t?'能':'不能'}}</small></span>
    </div>
    <div class="stack">
     <div>真实程序　上界 {{u}}，{{truth?'能':'不能'}}保证</div>
     <div>已知信息　{{u<100?'below，允许到 99':'any，允许任意 i32'}}</div>
     <div :class="{on:observed}">现有规则　{{observed?'替换为真':'保留比较'}}</div>
    </div>
    <div class="result" aria-live="polite">{{observed?'现有规则已经用上了这个保证。':possible?'只放宽使用者对 t 的限制就能恢复。':truth?'原程序有保证，但同一个状态下还存在没有保证的程序。需要更多信息。':'存在真实反例，保留比较是正确的。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
