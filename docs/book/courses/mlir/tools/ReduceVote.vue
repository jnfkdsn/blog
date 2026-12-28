<script setup>
import { ref, computed } from 'vue'
const at=ref(1)
const modes=['只删除无关函数','绕开加零','删除目标函数','删除必需属性']
const answers=computed(()=>[[24,18,24],[24,18,18],['缺入口','缺入口','缺入口'],['拒绝','拒绝','拒绝']][at.value])
</script>

<template>
  <section class="bench device-plot" aria-label="这次删改保留了哪一种失败">
    <strong>这次删改保留了哪一种失败</strong>
    <div class="bar"><button v-for="(m,i) in modes" :key="i" :aria-pressed="at===i" @click="at=i">{{ m }}</button></div>
    <div class="stack">
     <div v-for="(name,i) in ['D　直接展开','M　规范化后合并','N　跳过第一次规范化']" :key="name" class="band" :class="answers[i]===[24,18,24][i]?'on':'edge'">
     <span>{{ name }}</span><strong>{{ answers[i] }}</strong></div>
    </div>
    <div class="flow" aria-live="polite"><div>只重现错算<br><b>{{ at&lt;2?'保留':'放弃' }}</b></div><div>还需前缀触发<br><b>{{ at===0?'保留':'放弃' }}</b></div></div>
    <small>文件中任意别的函数返回 18，都不能计作目标入口的结果。</small>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
