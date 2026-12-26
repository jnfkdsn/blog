<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import { computed, ref } from 'vue'
const i=ref(1)
const examples=[[7,7],[7,9],[7,8],[7]]
const xs=computed(()=>examples[i.value])
function same(ns:number[]){return ns.every(n=>n===ns[0])?ns[0]:'未知'}
</script>
<template>
  <StudyFigure label="从入口到返回，两种合流位置">
    <div class="controls">
      <button v-for="(t,j) in ['7 和 7','7 和 9','7 和 8','8 不可达']" :key="t"
        :aria-pressed="i===j" @click="i=j">{{t}}</button>
    </div>
    <div class="routes" aria-live="polite">
      <div class="sheet">
        <b>沿路径先算</b>
        <div class="pair mono"><span v-for="(n,k) in xs" :key="k">{{n}} &amp; 1 → {{n&1}}</span></div>
        <div>合流得到 <strong class="value">{{same(xs.map(n=>n&1))}}</strong></div>
      </div>
      <div class="sheet">
        <b>先合流常量</b>
        <div class="pair">x 为 {{same(xs)}}</div>
        <div>按位与得到 <strong class="value">{{same(xs)==='未知'?'未知':1}}</strong></div>
      </div>
      <div>{{['两边的 x 本就相同。','两条路径取低位后相同，合流前的 x 不同。','两个返回值都能出现。','只有 7 到达，另一条边不贡献值。'][i]}}</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.routes{display:grid;gap:8px}.pair{display:flex;gap:10px;flex-wrap:wrap;margin:6px 0;background:var(--wash);padding:5px 8px;border-radius:5px}
</style>
