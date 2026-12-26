<script setup lang="ts">
import { ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'

const round = ref(3)
const note = [
  '两行从空集起步。此时只代表迭代初值。',
  'ping 有两次本地访问。pong 只能引用第 0 轮的空集。',
  'pong 按照原来的次序传参，首次得到上一轮 ping 的两项。',
  'ping 把 b 放在第一位传给 pong。上一轮的写随之移到 b，读移到 a。',
  'pong 收到扩大的集合。两边现在各有四项。',
  '再次交换参数没有带来新位置，两个方程都成立。'
]
const names = ['ping','pong']
const cells = ['a[0]', 'a[1]', 'b[0]', 'b[1]']
function since(row: number, col: number) {
  return row + (col === 0 || col === 3 ? 1 : 3)
}
</script>

<template>
  <StudyFigure label="同步迭代中，哪次访问刚传到另一行？">
    <div class="controls">
      <button v-for="(_, i) in note" :key="i" :aria-pressed="round===i" @click="round=i">第 {{ i }} 轮</button>
    </div>
    <div class="sheet grid mono">
      <span />
      <span v-for="c in cells" :key="c">{{ c }}</span>
      <template v-for="(name,r) in names" :key="name">
        <strong>{{ name }}</strong>
        <span v-for="(cell,c) in cells" :key="cell" :class="{active:round===since(r,c)}">
          {{ round < since(r,c) ? '·' : (c%2 ? '读' : '写') }}{{ round===since(r,c) ? '+' : '' }}
        </span>
      </template>
    </div>
    <div class="hint">每行的 a、b 都是该函数自己的形参。＋ 标出本轮新增。</div>
    <div aria-live="polite">{{ note[round] }}</div>
  </StudyFigure>
</template>

<style scoped>
.grid {display:grid;grid-template-columns:repeat(5,1fr);align-items:center;gap:7px 2px;text-align:center}
.grid span {padding:4px 0;border-radius:6px}
</style>
