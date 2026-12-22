<script setup>
import { computed, ref } from 'vue'
const shift = ref(0.03)
const common = ref(false)
const same = ref(false)
const val = computed(() => same.value ? 1 : -1)
const calc = x => 1 / (1 + Math.exp(0.02 - x))
const refp = calc(0)
const newp = computed(() => calc(common.value ? 0 : shift.value))
const values = computed(() => [
  ['原分布', refp, 0, 0.02],
  ['新分布', newp.value, shift.value, 0.02 + (common.value ? shift.value : 0)]
])
</script>
<template>
  <figure class="shift">
    <figcaption>两个位置的分数、概率与头输出</figcaption>
    <label>第一项分数的改变量　{{ shift.toFixed(2) }}
      <input v-model.number="shift" type="range" min="-2" max="2" step="0.01">
    </label>
    <label><input type="checkbox" v-model="common"> 第二项分数也加同样的量</label>
    <label><input type="checkbox" v-model="same"> 将第二个值从 −1 改成 1</label>
    <div v-for="[name, p, s, t] in values" :key="name" class="line">
      <div>{{ name }}　分数 {{ s.toFixed(2) }}，{{ t.toFixed(2) }}</div>
      <div class="pair" aria-hidden="true"><span :style="{width:(p*100)+'%'}"/></div>
      <div class="p"><span>位置 1　{{ p.toFixed(4) }}</span><span>位置 2　{{ (1-p).toFixed(4) }}</span></div>
    </div>
    <div class="y" aria-live="polite">值为 (1, {{ val }}) 时，输出从 {{ (refp+(1-refp)*val).toFixed(4) }} 变为 {{ (newp+(1-newp)*val).toFixed(4) }}。</div>
  </figure>
</template>
<style scoped>
.shift{margin:1.4rem 0;padding:16px;background:var(--vp-c-bg-soft);border-radius:12px;border:1px solid var(--vp-c-divider);font-size:.91rem;line-height:1.7;font-variant-numeric:tabular-nums}
figcaption,.y{font-weight:620}
label{display:block;margin:6px 0}
input{accent-color:#23897c;vertical-align:middle}
input[type=range]{display:block;width:100%;margin:8px 0}
.pair{height:14px;border-radius:4px;overflow:hidden;background:#9d89d9}
.pair span{display:block;height:100%;background:#289d89}
.p{display:flex;gap:5px;flex-wrap:wrap;justify-content:space-between;font-size:.83rem}
.line,.y{margin-top:12px}
</style>
