<script setup>
import { computed, ref } from 'vue'
const step=ref(1)
const phases=['取得 a','把 3 改为 5','取得 b','另取 c']
const copy=ref(true)
const width=computed(()=>!copy.value && step.value>0 ? 5:3)
</script>

<template>
<section class="bench" aria-label="调用者数组与唯一化存储">
  <div class="bar"><button v-for="(label,i) in phases" :key="i" :aria-pressed="i===step" @click="step=i">{{label}}</button></div>
  <label><input type="checkbox" v-model="copy">创建新条目时复制数组元素</label>
  <div class="flow">
    <div><small>调用者的数组</small>[2, {{step===0 ? 3 : 5}}]</div>
    <div><small>a · 插入时按 [2, 3] 查找</small>[2, {{width}}] · <b>{{8*width}} B</b></div>
    <div v-if="step>=2 && copy"><small>b · 新条目</small>[2, 5] · <b>40 B</b></div>
  </div>
  <div aria-live="polite" class="result">{{width===5 ? '反事实推演。a 的内容已经变了，查找依赖的键不再稳定，后续命中情况没有保证。' : step===3 ? 'c 又用 [2, 3] 查找，与 a 指向同一份存储。' : step===0 ? '此时两个数组的元素相同。' : '改动调用者的数组，原有 a 保持不变。'}}</div>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
