<script setup>
import { ref } from 'vue'
const mode = ref(0)
const seq = [['写入 9','读 X[0]'],['读 X[0]','写入 9'],['写入 9','读 Y[0]']]
</script>

<template>
  <section class="bench" aria-label="假定 X 和 Y 共用一格存储">
    <strong>假定 X 和 Y 共用一格存储</strong>
    <div class="bar">
      <button v-for="(item,k) in ['先写再读','先读再写','改读 Y']" :key="k" :aria-pressed="mode===k" @click="mode=k">{{item}}</button>
    </div>
    <div class="flow"><div v-for="(item,k) in ['定义 X',...seq[mode]]" :key="k">
      <small>第 {{k+1}} 步</small>{{item}}<br>
      存储内为 <b>{{k===0 || (mode===1 && k===1) ? 2:9}}</b>
    </div></div>
    <div class="result" aria-live="polite">需要 {{mode===2?9:2}}，读到 {{mode===1?2:9}}。<b>{{mode===0?'旧版本被覆盖':'这次读取正确'}}</b></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
