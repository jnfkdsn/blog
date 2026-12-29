<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const bias=ref(2)
const second=computed(()=>[-16,2].map(a=>Math.max(a+bias.value,0)))
</script>
<template>
<Panel title="公开入口只传 x，图入口要三项">
  <div class="switches"><button v-for="k in [2,22]" :key="k" :aria-pressed="bias===k" @click="bias=k">偏置 [1, {{k}}]</button></div>
  <div aria-live="polite">
    <div class="line">
      <div class="node"><span class="sub">状态 · weight</span>0　p_weight<br>3 × 2</div>
      <div class="node now"><span class="sub">状态 · bias</span>1　b_bias<br>[1, {{bias}}]</div>
      <div class="node"><span class="sub">用户 · 实参 0</span>2　x<br>2 × 3</div>
    </div>
    <div class="row"><span>mm</span><div>位置 2 × 位置 0<br>乘积第二列　<span>[−16, 2]</span></div></div>
    <div class="row"><span>add</span><div>加上位置 1 中的偏置 {{bias}}<br>结果第二列　<span>[{{bias-16}}, {{bias+2}}]</span></div></div>
    <div class="note">激活后第二列为 [{{second.join(', ')}}]。用户实参和乘积都没有变。</div>
  </div>
</Panel>
</template>
<style scoped>
.row div span { white-space: nowrap; }
</style>
