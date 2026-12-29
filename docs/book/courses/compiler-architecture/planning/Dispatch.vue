<script setup>
import { ref } from 'vue'
import Panel from './Diagram.vue'
const i=ref(0)
const stages=['区域','布局','存储','生成']
const cases=[
  ['宽度 3 编译失败',3,'普通矩阵、输出独立和运算次序都没变。试另一种宽度。'],
  ['逐点库禁止同址',2,'先前 Q 可以覆盖 H 的证明不适用。分配或顺序要重做。'],
  ['输入要求打包',1,'先找匹配布局，再估计转换的空间需求。'],
  ['要求 P，库只给 R',0,'这个库不能独立覆盖整段。先修订区域的输出安排。']
]
</script>

<template>
  <Panel title="替换候选时最早要回查哪项决定">
    <div class="switches">
      <button v-for="(v,k) in cases" :key="k" :aria-pressed="i===k" @click="i=k">{{v[0]}}</button>
    </div>
    <div class="boxes" style="--cols:4">
      <div v-for="(s,j) in stages" :key="s" class="node" :class="{now:j===cases[i][1]}">{{s}}<small class="sub">{{j<cases[i][1]?'沿用':j===cases[i][1]?'重选':'复查'}}</small></div>
    </div>
    <div class="note" aria-live="polite">{{cases[i][2]}}</div>
    <div class="sub">只改图中指定的一项。若复查后仍不可行，还可继续向前重选。</div>
  </Panel>
</template>
