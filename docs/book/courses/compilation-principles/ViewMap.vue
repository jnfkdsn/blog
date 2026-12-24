<script setup>
import { computed, ref } from 'vue'
import StorageFigure from './StorageFigure.vue'
const chosen = ref(5)
const changed = ref(false)
const separate = ref(false)
const B = i => 7 + Math.floor(i/2) + 12*(i%2)
const focus = computed(() => B(chosen.value))
const A = i => 1 + 2*i
const aRow = computed(() => Math.floor(focus.value / 6))
const aCol = computed(() => (focus.value % 6 - 1)/2)
const value = k => k === focus.value && changed.value ? 99 : k
function choose(i) {
  chosen.value = i
  changed.value = false
}
</script>

<template>
  <StorageFigure>
    <div>底层数组 Z　4 行 6 列</div>
    <div class="grid base">
      <span v-for="n in 24" :key="n" :class="{selected:focus===n-1}">{{value(n-1)}}</span>
    </div>
    <div class="views">
      <div>{{separate?'A 的独立副本':'视图 A'}}<div class="grid left">
        <span v-for="n in 12" :key="n" :class="{selected:!separate && focus===A(n-1)}">{{separate?A(n-1):value(A(n-1))}}</span>
      </div></div>
      <div>视图 B<div class="grid right">
        <button v-for="n in 8" :key="n" type="button" :class="{selected:chosen===n-1}" :aria-pressed="chosen===n-1"
          :aria-label="'选择 B 第 '+Math.floor((n-1)/2)+' 行第 '+((n-1)%2)+' 列'"
          @click="choose(n-1)">{{value(B(n-1))}}</button>
      </div></div>
    </div>
    <div class="controls">
      <button type="button" @click="changed=!changed">{{changed?'撤销写入':'写入 99'}}</button>
      <button type="button" :aria-pressed="separate" @click="separate=!separate">看原先的副本</button>
    </div>
    <div class="note" aria-live="polite">
      B[{{Math.floor(chosen/2)}}, {{chosen%2}}] → 位置 <b>{{focus}}</b> → 值 {{value(focus)}}<br>
      <template v-if="aCol%1">这一列没有被 A 选中。</template>
      <template v-else>A[{{aRow}}, {{aCol}}] 也在这里，值为 {{value(focus)}}。<template v-if="separate">副本中仍为 {{focus}}。</template></template>
    </div>
    <figcaption>点 B 中的一格，再试写入。高亮表示同一物理位置。每次换格时恢复初值。</figcaption>
  </StorageFigure>
</template>
<style scoped>
.base{grid-template-columns:repeat(6,1fr)}
.views{display:grid;grid-template-columns:3fr 2fr;gap:14px;margin:14px 0}
.left{grid-template-columns:repeat(3,1fr)}
.right{grid-template-columns:repeat(2,1fr)}
.right button{cursor:pointer;text-decoration:underline;text-underline-offset:3px}
</style>
