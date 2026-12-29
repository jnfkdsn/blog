<script setup>
import { computed, ref } from 'vue'
import traces from '../../../../examples/mlir/workshop/arrays/walk.json'

const layout = ref(0)
const round = ref(1)
const sample = computed(() => traces[layout.value])
function select(i) {
  layout.value = i
  round.value = 1
}
const paths = computed(() => [
  { title: '按源程序顺序读', readFrom: round.value
      ? sample.value.sequential[round.value - 1].cells : sample.value.initial,
    step: sample.value.sequential[round.value] },
  { title: '先保存所有输入', readFrom: sample.value.initial,
    step: sample.value.snapshot[round.value] },
])
const first = computed(() => sample.value.sequential.findIndex(
  (step, i) => step.value !== sample.value.snapshot[i].value))
</script>

<template>
  <figure class="sweep">
    <div class="controls" role="group" aria-label="两个视图的相对位置">
      <button v-for="(label, i) in ['b 向右一格','同起点','b 向左一格']" :key="i" type="button"
        :aria-pressed="layout === i" @click="select(i)">{{ label }}</button>
    </div>
    <div class="grid">
      <div v-for="(x, j) in sample.initial" :key="j">
        <small>位置 {{ j }}</small>
        <b>{{ x }}</b>
        <span v-if="j >= sample.a && j < sample.a + 3" class="read">a[{{ j - sample.a }}]</span>
        <span v-else>·</span>
        <span v-if="j >= sample.b && j < sample.b + 3" class="write">b[{{ j - sample.b }}]</span>
        <span v-else>·</span>
      </div>
    </div>
    <div class="controls" role="group" aria-label="查看哪一轮">
      <button v-for="i in [0,1,2]" :key="i" type="button"
        :aria-pressed="round === i" @click="round = i">i = {{ i }}</button>
    </div>
    <div aria-live="polite" aria-atomic="true">
      <div class="paths">
        <section v-for="p in paths" :key="p.title">
          <strong>{{ p.title }}</strong>
          <div class="row">读入
            <span v-for="(x, j) in p.readFrom" :key="j" :class="{ read: j === p.step.read }">{{ x }}</span>
          </div>
          <div class="effect">位置 {{ p.step.read }} 读到 <b>{{ p.step.value }}</b>，向位置 {{ p.step.write }} 写 <b>{{ p.step.result }}</b></div>
          <div class="row">写后
            <span v-for="(x, j) in p.step.cells" :key="j" :class="{ write: j === p.step.write }">{{ x }}</span>
          </div>
        </section>
      </div>
      <figcaption v-if="first < 0">这三轮读到的数都相同。试着从第 0 轮开始，找出每次写入覆盖的位置何时被读取。</figcaption>
      <figcaption v-else-if="round === 0">两边都写入 3。下一轮读位置 1 时，能读到这次写入吗？</figcaption>
      <figcaption v-else-if="round === first">第一次分歧在读位置 1 时出现。源程序读到刚写入的 3，预先保存的输入仍是 9。</figcaption>
      <figcaption v-else>两边都执行了三轮，返回值相同，留给调用者的整块存储却不同。</figcaption>
    </div>
  </figure>
</template>

<style scoped>
.sweep { margin: 24px 0; padding: 16px; background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider); border-radius: 14px; line-height: 1.6; font-size: 14px; font-variant-numeric: tabular-nums; }
.controls { display: flex; gap: 6px; flex-wrap: wrap; }
button { border: 1px solid var(--vp-c-divider); background: var(--vp-c-bg); padding: 5px 9px; border-radius: 8px; }
button[aria-pressed=true] { background: var(--vp-c-brand-3); color: white; border-color: transparent; }
button:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
.grid, .paths, .row { display: grid; gap: 6px; }
.grid { grid-template-columns: repeat(4,minmax(0,1fr)); margin: 14px 0 18px; }
.grid div { display: grid; text-align: center; background: var(--vp-c-bg); padding: 6px; border-radius: 8px; }
small, figcaption { color: var(--vp-c-text-2); }
.grid b { font-size: 18px; }
span { border-radius: 5px; font-family: var(--vp-font-family-mono); }
.grid span { margin-top: 3px; }
.read { background: var(--vp-c-brand-soft); color: var(--vp-c-brand-1); font-weight: bold; }
.write { background: var(--vp-c-warning-soft); color: var(--vp-c-warning-1); font-weight: bold; }
.paths { grid-template-columns: repeat(auto-fit, minmax(min(100%,225px),1fr)); gap: 10px; margin: 12px 0; }
section { background: var(--vp-c-bg); padding: 12px; border-radius: 9px; }
.effect { margin: 7px 0; }
.row { grid-template-columns: 2.3em repeat(4, minmax(0,1fr)); margin-top: 7px; }
.row span { text-align: center; }
@media (max-width: 440px) {
  .sweep { padding: 12px; }
  button { padding: 5px 7px; font-size: 13px; }
}
</style>
