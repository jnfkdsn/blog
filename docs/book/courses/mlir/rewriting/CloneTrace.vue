<script setup>
import { computed, ref } from 'vue'
const x = ref(-3), y = ref(4), copy = ref(false)
const cond = computed(() => (copy.value ? y.value : x.value) < 0)
const rhs = computed(() => cond.value ? -y.value : y.value)
const actual = computed(() => Math.abs(x.value) - rhs.value)
const want = computed(() => Math.abs(x.value) - Math.abs(y.value))
</script>

<template>
<div class="bench">
    <div class="bar">
      <label>x = {{ x }} <input type="range" min="-4" max="4" v-model.number="x"></label>
      <label>y = {{ y }} <input type="range" min="-4" max="4" v-model.number="y"></label>
    </div>
    <label><input type="checkbox" v-model="copy">先克隆比较，再克隆选择</label>
    <div aria-live="polite">
      <div class="flow">
        <div><small>左边的选择</small><b>x &lt; 0 为{{ x < 0 ? '真' : '假' }}</b><br>
          交出 {{x < 0 ? '−x' : 'x'}} = {{Math.abs(x)}}</div>
        <div><small>右边的选择</small><b>{{copy?'y':'x'}} &lt; 0 为{{cond ? '真' : '假'}}</b><br>
          交出 {{cond ? '−y' : 'y'}} = {{rhs}}</div>
      </div>
      <div class="result">实际相减得 <b>{{actual}}</b>，期望 {{want}}。{{copy?'两次选择各有自己的条件。':(actual===want?'这对输入没暴露问题，右边仍用旧条件。':'右边误用 x 的符号决定是否给 y 取负。')}}</div>
    </div>
  </div>
</template>

<style scoped>
@import './workbench.css';

</style>
