<script setup>
import { ref } from 'vue'
const t=ref(2)
const moves=['调用 both','再调用 last','修改第一份 Z','释放第二份 Z','释放第一份 Z','释放 C']
const counts=[2,3,3,2,1,0]
const labels=['C','第一次的 Z','第二次的 Z']
</script>

<template>
  <section class="bench" aria-label="三个返回对象的存活区间">
    <strong>三个返回对象的存活区间</strong>
    <div class="bar"><button v-for="(item,k) in moves" :key="item" :aria-pressed="k===t" @click="t=k">{{item}}</button></div>
    <small>选择一个时刻。每列是完成该步后的状态，实色表示仍然存活。</small>
    <div v-for="(label,k) in labels" :key="label" class="interval">
      <span>{{label}}</span>
      <i v-for="(_,j) in moves" :key="j" :class="{active:j>=(k===2?1:0) && j<5-k,now:t===j}">{{j+1}}</i>
    </div>
    <div class="result" aria-live="polite">第 {{t+1}} 步后存活 <b>{{counts[t]}} 块</b>。{{['先保留两份结果。','第二次调用不能借用这两块。','非空时改写第一份 Z，另外两份不变。','第一份结果仍在。','再次检查 C。','所有返回对象均已归还。'][t]}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.interval{display:grid;grid-template-columns:5.7rem repeat(6,1fr);align-items:center;gap:.3rem;margin:.8rem 0}
.interval i{text-align:center;background:var(--vp-c-bg);font:normal .8rem/1.5rem var(--vp-font-family-mono);border-radius:3px;color:var(--vp-c-text-2)}
.interval i.active{background:var(--tone);color:var(--vp-c-bg)}
.interval i.now{outline:2px solid var(--vp-c-text-1);outline-offset:1px}
</style>
