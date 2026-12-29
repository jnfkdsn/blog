<script setup>
import { ref } from 'vue'
import Panel from './Diagram.vue'
const route = ref(0)
const paths = [
  ['M B A', 'M T'],
  ['M B A', 'M D + A', '整层库'],
  ['M B A', 'M D + A', 'M B A']
]
</script>

<template>
  <Panel title="从同一个偏置操作出发">
    <div class="switches">
      <button v-for="(s,i) in ['先合并','先展开','展开后重新识别']" :key="s" :aria-pressed="route===i" @click="route=i">{{s}}</button>
    </div>
    <div v-for="(nodes,i) in paths" :key="i" class="row">
      <span>{{ ['合并','委托','往返'][i] }}</span>
      <span class="mono" :class="{'mark':route===i}">{{ nodes.join(' → ') }}</span>
    </div>
    <div class="note" aria-live="polite">{{ ['B 已经藏进 T，整层匹配没有入口。','D 和加法在图上可见。整层库取得了这次计算。','第三个程序回到第一行的起点。继续交替使用这两条规则，路径就没有终点。'][route] }}</div>
  </Panel>
</template>
