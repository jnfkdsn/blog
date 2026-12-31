<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["第 5 代","版本已过期","仅一层缺尾部"]
const n=computed(()=>[16,0,12][pick.value])
</script>

<template>
  <figure class="di cp ep" data-demo="PrefixLease">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">目录声称覆盖前 16 项 · 每格 4 项</div>
    <template v-for="(label,i) in ['层 0','层 1','其余各层']" :key="label">
      {{label}}
      <div class="cells" style="--n:4">
        <div v-for="j in 4" :key="j" :class="pick===1||pick===2&&i===1&&j===4?'mark':'on'">{{4*j-4}}–{{4*j-1}}</div>
      </div>
    </template>
    <div class="segments"><span v-if="n" :style="{flex:n}">{{n}} 项</span><span :style="{flex:27-n}">算 {{27-n}} 项</span></div>
    <div class="readout" aria-live="polite">{{['取回 16 项，后 11 项由 D 计算。','未取得对象，重算 27 项。','共同可用 12 项，按连续前缀重算 15 项。'][pick]}}</div>
    <figcaption>橙色区间不可用。前两种有双进程实测，最后一种为缺层推演。</figcaption>
  </figure>
</template>
