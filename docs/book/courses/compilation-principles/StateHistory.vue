<script setup>
import {computed, ref} from 'vue'
import Panel from './StorageFigure.vue'

const mode = ref(0)
const count = ref(2)
const calls = [3, -1, 4]
const totals = [3, 2, 6]
const shown = computed(() => calls.slice(0, count.value).map((x, i) => {
  const before = mode.value === 1 || i === 0 ? 0 : totals[i - 1]
  const now = mode.value === 2 ? totals[count.value - 1] : before + x
  return {before, x, then: before + x, now, bad: now !== totals[i]}
}))
</script>

<template>
  <Panel>
    <strong>再读以前拿到的结果</strong>
    <div class="controls" aria-label="更新方式" role="group">
      <button v-for="(s,i) in ['传状态，返回副本','每次清零','都返回同一格']"
        :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button>
    </div>
    <div class="controls">执行到
      <button v-for="n in 3" :key="n" :aria-pressed="count===n" @click="count=n">第 {{n}} 次</button>
    </div>
    <div class="grid history"><span>调用</span><span>旧值＋增量</span><span>当时读</span><span>现在读</span></div>
    <div v-for="(row,i) in shown" :key="i" class="grid history">
      <span>{{i+1}}</span><span>{{row.before}} {{row.x<0?'−':'+'}} {{Math.abs(row.x)}}</span>
      <span>{{row.then}}</span><span :class="row.bad?'warning':'selected'">{{row.now}}{{row.bad?' ✗':''}}</span>
    </div>
    <div class="note" aria-live="polite">期望保留 {{totals.slice(0,count).join('、')}}。
      <template v-if="count===1">三种方式在第一次调用后还无法区分。</template>
      <template v-else-if="mode===1">第二次从 0 开始，少了第一批的 3。</template>
      <template v-else-if="mode===2">所有记录指向同一格，现在只能读到最后一次写入的 {{totals[count-1]}}。</template>
      <template v-else>内部状态继续更新，每次交出的副本各自保留。</template>
    </div>
  </Panel>
</template>
<style scoped>
.history {grid-template-columns: .7fr 1.45fr 1fr 1fr}
</style>
