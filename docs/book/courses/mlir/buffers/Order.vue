<script setup>
import { ref } from 'vue'
const reverse = ref(false)
const owned = ref(false)
</script>

<template>
  <section class="bench" aria-label="两个操作竞争同一个可写的 X">
    <strong>两个操作竞争同一个可写的 X</strong>
    <div class="bar">
      <button :aria-pressed="!reverse" @click="reverse=false">先分析加一</button>
      <button :aria-pressed="reverse" @click="reverse=true">先分析填充</button>
    </div>
    <small>执行次序始终是先加一，再填充。</small>
    <div class="flow">
      <div>A　加一<br><b>{{reverse?'另开空间，先复制 X':'原地写 X'}}</b><small>[3, 5, 7, 9]</small></div>
      <div>B　填充<br><b>{{reverse?'原地写 X':'直接填充新空间'}}</b><small>[20, 20, 20, 20]</small></div>
    </div>
    <label><input v-model="owned" type="checkbox">按下一章的约定交付独立结果</label>
    <div class="result" aria-live="polite">
      X 留下{{reverse?' B':' A'}} 的值。{{owned?'返回前再复制这份结果。':'此时它仍与一个结果共用分配。'}}<br>
      分配 <b>{{1+Number(owned)}}</b> 次，复制 <b>{{Number(reverse)+Number(owned)}}</b> 次。
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
