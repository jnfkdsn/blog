<script setup>
import { ref } from 'vue'
const k=ref(3)
const names=['out','A','B','D','bias']
const fields = ['0–6','7–13','14–20','21–25']
</script>

<template>
  <section class="bench" aria-label="沿包装函数追踪五个指针">
    <strong>沿包装函数追踪五个指针</strong>
    <div class="bar">
      <button v-for="(name,i) in names" :key="name" :aria-pressed="i===k" @click="k=i">{{name}}</button>
    </div>
    <div class="flow">
      <div>包装函数<br><b>第 {{k}} 号指针</b><small>{{k?'从描述符加载':'向 Pair 写入'}}</small></div>
      <div>内部 @both<br><b>{{k?'参数 '+fields[k-1]:'返回值'}}</b><small>{{k===0?'C、Z 的两个描述符':k===4?'2 个指针，3 个整数':'2 个指针，5 个整数'}}</small></div>
    </div>
    <div class="slots" aria-hidden="true"><i v-for="i in 26" :key="i" :class="{on:k>0 && i>(k-1)*7 && i<=k*7}"></i></div>
    <div aria-live="polite">{{k?'高亮项来自 '+names[k]+'。':'out 保存返回对象，不占内部函数的输入位置。'}}<small>内部 26 个参数按 0 到 25 编号。</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.slots{display:grid;grid-template-columns:repeat(26,1fr);gap:2px;margin:1.25rem 0 .75rem}
.slots i{height:1.35rem;background:var(--vp-c-divider)}
.slots .on{background:var(--tone)}
</style>
