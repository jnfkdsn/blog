<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const mode = ref(1)
const data = computed(() => mode.value ? {
  slots:[5,9,10,3], text:'代码生成器把元组放进约好的 3 号槽。运行时按形参数量找到它。'
} : {slots:[4,8,9], text:'解释器从 ret 的操作数读出 9 号槽，取出整个元组。'})
</script>

<template>
  <Panel title="同一对对象在两套寄存器表里的位置">
    <div class="switches"><button v-for="(n,i) in ['字节码','编译型入口']" :key="n" :aria-pressed="mode===i" @click="mode=i">{{n}}</button></div>
    <div class="boxes"><div class="node" v-for="j in [0,1]" :key="j">{{j?'激活 Y':'乘积 C'}}<span class="sub">槽 {{data.slots[j]}}</span></div></div>
    <div class="center">↓ make_tuple</div>
    <div class="node" :class="{now:!mode}">槽 {{data.slots[2]}}　(C, Y)</div>
    <template v-if="mode"><div class="center">↓ copy</div><div class="node now">槽 3　(C, Y)</div></template>
    <div class="center">↓ {{mode?'读取约定的结果槽':'ret %9'}}</div>
    <div class="note" aria-live="polite">{{data.text}} 槽中持有对象，图中箭头不表示复制数组。</div>
  </Panel>
</template>
