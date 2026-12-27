<script setup>
import { ref, computed } from 'vue'
const x=ref(20)
const diff=computed(()=>(x.value-22)|0)
const rev=computed(()=>(22-x.value)|0)
</script>

<template>
  <section class="bench">
    <small>真边 · 固定第二分量 22，选择第一分量</small>
    <div class="bar"><button v-for="a in [20,22,-2147483626,-2147483648]" :key="a" :aria-pressed="x===a" @click="x=a">{{a}}</button></div>
    <div class="flow"><div>正常 · a − b<br><b>{{diff}}</b></div><div>错序 · b − a<br><b>{{rev}}</b></div></div>
    <div class="result" aria-live="polite">{{diff===rev?'仅凭这次观察无法区分':'返回值能区分两版'}}<br><small>两版记录相同 · [{{(x+22)|0}}, 5]。按 i32 读取低 32 位。</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
