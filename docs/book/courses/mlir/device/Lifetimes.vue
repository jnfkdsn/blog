<script setup>
import { ref } from 'vue'

// Each column is a cut after a hand-off. A and B have different L1 release events.
const steps = [
  ['MTE2', '入', '两份 L1 输入就绪', 'MTE2 分别发布 A 与 B。选择第一个 L1 区域时，A 用事件 0，B 用事件 2。'],
  ['MTE1', '0', '第 0 段装入半区 0', 'MTE1 取得初始空闲许可，装好两侧数据，通知 M。L1 还要供后两段读取。'],
  ['MTE1', '1', '第 1 段装入半区 1', '另一对半区也有初始许可。这一步不用等 M 归还半区 0。此刻两对半区都不能覆盖。'],
  ['M', '0', '前 64 项已累加', 'M 用完第 0 段，归还半区 0。第 1 段仍占用半区 1。L0C 开始保存部分和。'],
  ['MTE1', 'A', '第 2 段的 A 已装好', 'MTE1 可以归还 L1 的 A 区。B 还有最后一次读取，M 也还不能使用这对半区计算第 2 段。'],
  ['MTE1', 'B', '第 2 段的 B 已装好', 'L1 的 B 区也已归还。半区 0 再次就绪，里面是最后 17 项。此时 L1 可以复用，L0A、L0B 仍有读者。'],
  ['M', '1', '前 128 项已累加', 'M 归还半区 1。还差第 2 段，FIX 此时读走 L0C 就会漏掉最后 17 项。'],
  ['M', '2', '145 项全部累加完毕', '半区 0 已归还。外层通知 FIX 可以写回，L0C 仍须保留到 FIX 读完。'],
  ['FIX', '出', '结果已写回', 'FIX 通知 M 可以重用 L0C。这块输出的最后一位片上读者已经离开。']
]
const current = ref(5)
const units = ['MTE2', 'MTE1', 'M', 'FIX']
// [first column, first column after release, data] with one-based columns.
const stores = [
  ['L1 · A', [[1,5,'A']]],
  ['L1 · B', [[1,6,'B']]],
  ['L0A₀', [[2,4,'0'],[5,8,'2']]],
  ['L0B₀', [[2,4,'0'],[6,8,'2']]],
  ['L0A₁', [[3,7,'1']]],
  ['L0B₁', [[3,7,'1']]],
  ['L0C', [[4,9,'Σ']]]
]
const live = (spans, n) => spans.find(([start,end])=>start<=n && n<end)?.[2]
</script>

<template>
  <section class="bench device-plot lifetime" aria-label="三段矩阵乘加的事件顺序与存储寿命">
    <strong>四个执行单元，三段 K 的存储寿命</strong>
    <small>点列号看交接后的状态。列按依赖排序，不代表经过的周期。</small>
    <div class="lane ticks">
      <span>交接</span>
      <button v-for="(s,i) in steps" :key="i" :aria-pressed="current===i"
        :aria-label="'第 '+(i+1)+' 步，'+s[2]" @click="current=i">{{i+1}}</button>
    </div>
    <div class="lane" v-for="unit in units" :key="unit">
      <span>{{unit}}</span>
      <span v-for="([name,mark],i) in steps" :key="i" class="slot"
        :class="{chosen:current===i,event:name===unit}">{{name===unit?mark:''}}</span>
    </div>
    <small>下标是半区号，格内数字是段号。下方空格表示无需保留旧值。</small>
    <div class="lane" v-for="([place,spans]) in stores" :key="place">
      <span>{{place}}</span>
      <span v-for="n in steps.length" :key="n" class="slot"
        :class="{chosen:current===n-1, held:live(spans,n), released:spans.some(([,end])=>end===n)}">{{live(spans,n)}}</span>
    </div>
    <small>Σ 是累加结果。虚线标出刚归还的位置。</small>
    <div class="result" aria-live="polite">
      <b>{{current+1}} · {{steps[current][0]}}　{{steps[current][2]}}</b>
      <div>{{steps[current][3]}}</div>
    </div>
  </section>
</template>

<style scoped>
@import './devices.css';
.lifetime small { display:block;margin:.5rem 0 }
.lane {display:grid;grid-template-columns:3.45rem repeat(9,minmax(0,1fr));gap:3px;align-items:center;margin:3px 0;font:500 .84rem/1.45 var(--vp-font-family-mono)}
.lane button,.lane .slot {display:grid;place-items:center;padding:0;min-width:0;min-height:1.6rem;border-radius:4px;background:var(--vp-c-bg);font-weight:600}
.lane button {min-height:2rem}
.lane button[aria-pressed=true],.lane .event {background:var(--vp-c-brand-3);color:var(--vp-c-white)}
.lane .held {background:var(--vp-c-brand-soft);color:var(--tone)}
.lane .released {border:1px dashed var(--vp-c-text-2)}
.lane .chosen {outline:1.5px solid var(--vp-c-text-1);outline-offset:-1px}
.lane .chosen.released {outline:none;border:2px dashed var(--vp-c-text-1);background:var(--vp-c-warning-soft)}
@media(max-width:480px){.lane{gap:2px;font-size:.76rem;grid-template-columns:2.85rem repeat(9,minmax(0,1fr))}}
</style>
