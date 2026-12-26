<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const delta=ref(2), r=ref(1)
const last=computed(()=>delta.value===2 ? 3 : 0)
function select(k:number){delta.value=k;r.value=0}
const steps=[
  '只看块、操作和类型，两个 φ 还按前驱排好顺序。尚未比较操作数。',
  '两个加法的第二个操作数不同。复制仍读到加法原来的共同类。',
  '两条复制的输入已分开，φ 尚未看到复制之间的区别。',
  '两个 φ 的回边输入属于不同类，入口一栏仍然匹配。'
]
const names=['加法 a、b','复制 i₁、j₁','循环头 i、j']
</script>

<template>
  <StudyFigure label="同步细化三对候选定义">
    <div class="controls">
      <button v-for="k in [1,2]" :key="k" :aria-pressed="delta===k" @click="select(k)">b = j + {{k}}</button>
    </div>
    <div class="sheet" aria-live="polite">
      <div v-for="(name,i) in names" :key="i" class="pair">
        <div>{{name}}</div>
        <span class="pairing" :class="{value:r<=i}">{{r<=i?'同一类':'已分开'}}</span>
      </div>
    </div>
    <div class="controls">
      <button :disabled="r===0" @click="r--">上一轮</button>
      <b>{{r===0?'初始划分':'第 '+r+' 轮'}}</b>
      <button :disabled="r===last" @click="r++">下一轮</button>
    </div>
    <div>{{steps[r]}}</div>
    <div class="hint">{{r===last?'再核对一轮没有分裂，当前划分稳定。':'此时还不能据此替换。下一轮只读刚得到的划分。'}}</div>
  </StudyFigure>
</template>

<style scoped>
.pair {display:flex;align-items:center;justify-content:space-between;padding:7px;gap:4px}
.pair+.pair {border-top:1px solid var(--line)}
.pairing {padding:3px 8px;border-radius:6px;white-space:nowrap}
.pairing.value {background:var(--wash)}
</style>
