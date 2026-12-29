<script setup>
import { ref } from 'vue'
import Panel from './Diagram.vue'
const pick = ref(0)
const cases = [
  ['HPR', 'H → Q → R', 'HPR → Q → HPR', true],
  ['PR', 'H → Q → R，H → P', 'H → Q → PR，H → PR', false],
  ['只有 AC', 'B → C，A → D，B → D', 'B → AC → D，B → D', false],
  ['只有 BD', 'A → D，B → C，A → C', 'A → BD → C，A → C', false],
  ['AC 与 BD', 'A → D，B → C', 'AC → BD → AC', true]
]
</script>

<template>
  <Panel title="单独收缩和同时收缩">
    <div class="switches">
      <button v-for="(c,i) in cases" :key="i" @click="pick=i" :aria-pressed="pick===i">{{c[0]}}</button>
    </div>
    <div class="row"><span>原图</span><span>{{pick<2?'H 分给 P、Q，两者汇合到 R':'A 和 B 都传给 C 和 D'}}</span></div>
    <div class="row"><span>关键边</span><span>{{cases[pick][1]}}</span></div>
    <div class="row"><span>收缩后</span><strong :class="cases[pick][3]?'alert':'mark'">{{cases[pick][2]}}</strong></div>
    <div class="note" aria-live="polite">{{cases[pick][3]?'有环。沿箭头回到了起点，两个调用都要等对方。':'无环。按依赖的先后就能排出启动顺序。'}}</div>
  </Panel>
</template>
