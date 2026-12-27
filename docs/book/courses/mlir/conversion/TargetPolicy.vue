<script setup>
import { ref, computed } from 'vue'
const modes=['完整','部分','分析','函数递归合法']
const i=ref(1)
const lines=[
['尝试展开','未知，无法处理','失败。不能交付这次改写。'],
['改写为 maxsi、minsi','保留，读取新结果','成功。剩下一条未处理的原操作。'],
['可合法化','不可合法化','查询结束。输入上的两条限幅都仍在。'],
['未访问','未访问','成功。函数连同内部整体被接受。']
]
</script>

<template>
  <section class="bench">
    <div class="bar"><button v-for="(label,k) in modes" :key="label" :aria-pressed="k===i" @click="i=k">{{ label }}</button></div>
    <small>func.func @two · {{ i===3?'调整目标，仍用完整转换':'相同目标，相同模式集' }}</small>
    <div class="flow" aria-live="polite"><div v-for="(s,k) in ['my.clamp','my.opaque_clamp']" :key="s"><span class="mono">{{ s }}</span><br><b>{{ lines[i][k] }}</b></div></div>
    <div class="result">{{ lines[i][2] }}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
