<script setup>
import {ref,computed} from 'vue'
const examples = [
  ['静态矛盾',[4,null,5],[4,4,5]],
  ['部分已知',[4,null,4],[4,3,4]],
  ['全动态',[null,null,null],[4,4,1]],
  ['空列',[0,0,0],[0,0,0]]
]
const id=ref(0)
const valid=ref(false)
const type=computed(()=>examples[id.value][1])
const observed=computed(()=>valid.value?[4,4,4]:examples[id.value][2])
</script>
<template>
  <section class="bench" aria-label="列数的静态和动态相容条件">
    <div class="bar">
      <button v-for="(e,i) in examples" :key="i" :aria-pressed="id===i" @click="id=i;valid=false">{{e[0]}}</button>
    </div>
    <div class="triplet">
      <div v-for="(s,i) in ['B1','D1','b0']" :key="s">
        <small>{{s}}</small><b>{{type[i]??'?'}}</b>
        <small v-if="id!==0">实际 {{observed[i]}}</small>
      </div>
    </div>
    <label v-if="id===1 || id===2"><input type="checkbox" v-model="valid">换成相容输入</label>
    <div class="result" aria-live="polite">
      <template v-if="id===0">静态拒绝。B1 = 4，b0 = 5，D1 仍未知。</template>
      <template v-else-if="id===3">三个已知的 0 相等，无须再检查列数。</template>
      <template v-else>
        <small>静态验证通过。只列出 N 组的运行时比较。</small>
        <div>B1 = D1　{{observed[0]===observed[1]?'成立':'失败'}}</div>
        <div v-if="id===2">B1 = b0　{{observed[0]===observed[2]?'成立':'失败'}}</div>
      </template>
    </div>
  </section>
</template>
<style scoped>
@import '../rewriting/workbench.css';
.triplet {display:grid;grid-template-columns:repeat(3,1fr);gap:.5rem;margin:1rem 0}
.triplet div {padding:.6rem .15rem;border-radius:7px;background:var(--vp-c-bg);text-align:center}
.triplet b {font-size:1.25rem}
</style>
