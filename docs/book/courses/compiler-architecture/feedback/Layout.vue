<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const target=ref('A')
</script>
<template>
  <Diagram title="固定 A 版的物理顺序，改变本轮的目标">
    <div class="switches">
      <button v-for="t in ['A','B']" :key="t" :aria-pressed="target===t" @click="target=t">调用 {{t}}(7)</button>
    </div>
    <div class="sub">下列三个块按地址递增排列，中间的循环控制已简化。初始和为 9。</div>
    <div aria-live="polite">
      <div class="row">
        <strong>块 4</strong><span>先给 %rax 放入 7。{{target==='A'?'比较相等，往下走。':'比较不等，跳到块 5。'}}</span>
      </div>
      <div class="row">
        <strong>块 6</strong><span class="mark">接到 {{target==='A'?'7，累计到 16':'21，累计到 30'}}，转去下一轮或返回。</span>
      </div>
      <div class="row">
        <strong>块 5</strong><span :class="target==='A'?'sub':'alert'">{{target==='A'?'本轮跳过此块。':'调用 B，%rax 改为 21，跳回块 6。'}}</span>
      </div>
      <div class="note">本轮实际经过　{{target==='A'?'4 → 6':'4 → 5 → 6'}}</div>
    </div>
  </Diagram>
</template>
