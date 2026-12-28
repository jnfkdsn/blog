<script setup>
import { ref, computed } from 'vue'
const at = ref(2)
const stages = [
 ['输入',['17','2 × 4','加 0','−1 × 1'],24,'两次移动之间有一条加法。'],
 ['规范化',['17','2 × 4','−1 × 1'],24,'消去加零，返回值仍要经过两次移动。'],
 ['合并',['17','1 × 1'],18,'第二次移动直接读取 17。原来的第一次移动还在函数体里。'],
 ['清理',['17','1 × 1'],18,'删去没有使用者的移动，没有改变结果。'],
 ['展开',['17','加 1'],18,'算术替代移动，答案已经是 18。'],
 ['折叠',['18'],18,'返回值现在直接来自常量。']
]
const s = computed(()=>stages[at.value])
</script>

<template>
  <section class="bench device-plot" aria-label="每次变换后，返回值依赖哪些计算">
    <strong>每次变换后，返回值依赖哪些计算</strong>
    <div class="bar"><button v-for="(row,i) in stages" :key="i" :aria-pressed="i===at" @click="at=i">{{ i }} {{ row[0] }}</button></div>
    <small>从起点沿定义与使用走到 return</small>
    <div class="chain">
      <template v-for="(term,i) in s[1]" :key="i"><i v-if="i">→</i><span>{{ term }}</span></template>
      → <span :class="s[2]===24?'active':'bad'">返回 {{ s[2] }}</span>
    </div>
    <div v-if="at===2" class="chain"><span>17</span> → <span>2 × 4</span> → 25　无人使用</div>
    <div class="result" aria-live="polite">{{ s[3] }}</div>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
