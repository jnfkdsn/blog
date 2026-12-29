<script setup>
import { ref } from 'vue'
import Panel from '../planning/Diagram.vue'
const choice=ref(0)
const request=ref(0)
const results=[
['修改外层 return 并更新公开签名。','复用区域，核实两块缓冲的要求后交换实参。','若不允许在外层重算 C，就得修改区域接口，让它也交出 C。'],
['区域返回时已经完成后处理。需要在内部插入观测点或拆开区域。','即使 c 已绑定到外部存储，也缺少在两步之间获得控制的机会。','需要在乘积仍可得时观测它。区域甚至可能从未存下完整的 C。']
]
</script>

<template>
  <Panel title="改变区域接口，观察可替换的范围">
    <div class="switches"><button v-for="(n,i) in ['要求返回 Y、C','后处理前观察 C']" :key="n" :aria-pressed="request===i" @click="request=i">{{n}}</button></div>
    <div class="sub">外层计划可以单独替换。已编译区域的接口为</div>
    <div class="switches"><button v-for="(n,i) in ['返回 c 和 y','写入两块同规格空间','只返回 y']" :key="n" :aria-pressed="choice===i" @click="choice=i">{{n}}</button></div>
    <div class="node">外层入口</div>
    <div class="node now">乘法 → 后处理<span class="sub">区域内没有回调</span></div>
    <div class="node">外层交付</div>
    <div class="note" aria-live="polite">{{results[request][choice]}}</div>
  </Panel>
</template>
