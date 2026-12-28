<script setup>
import { ref, computed } from 'vue'
const width = ref(6)
const b = ref(0)
const status = t => t>=4 ? '多余线程' : 4*b.value+t>=10 ? '越过末尾' : '写 '+(4*b.value+t)
const active = computed(() => b.value===2?2:4)
</script>

<template>
  <section class="bench device-plot" aria-label="组宽与两层条件">
    <strong>组宽与两层条件</strong>
    <div class="bar">组宽 <button v-for="v in [2,4,6]" :key="v" @click="width=v" :aria-pressed="v===width">{{v}}</button></div>
    <div class="bar">组号 <button v-for="i in [0,1,2]" :key="i" @click="b=i" :aria-pressed="i===b">{{i}}</button></div>
    <div v-if="width>=4" class="cells" style="--n:2">
      <span v-for="p in width" :key="p" :class="p>4?'dim':p>active?'edge':'on'">t = {{p-1}} · {{status(p-1)}}</span>
    </div>
    <div class="result" aria-live="polite">
      <template v-if="width===2">应用变换失败。两份资源不足以一对一承接四次迭代，没有产生这一组的启动体。</template>
      <template v-else>逻辑范围排除 {{width-4}} 个，数据边界再排除 {{4-active}} 个，实际写入 {{active}} 项。<span v-if="width===6 && b!==2">若漏掉外层检查，t = 4 会重复写下一组的位置 {{4*b+4}}。</span></template>
    </div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
