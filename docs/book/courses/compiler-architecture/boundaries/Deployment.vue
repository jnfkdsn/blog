<script setup>
import { computed, ref } from 'vue'
import Panel from './Panel.vue'
const cases = [
  { name:'训练回调', host:'Python', halves:['可编译区域 A','可编译区域 B'], log:'Python 回调',
    path:['X、本轮的 W','乘积 C','C、本轮的 b'], carry:'两段计算的入口和恢复 Python 执行的位置',
    rule:'下一轮可以换一份权重。若代码只依赖形状和类型，传入新值就够了。' },
  { name:'离线部署', host:'本地入口', halves:['CPU 乘法','CPU 后处理'], log:'本地日志接口',
    path:['X、装载的 W','C 的首元素','C、装载的 b'], carry:'预编译入口、参数、日志接口约定与运行库依赖',
    rule:'部署机没有 Python。这里假设日志需求固定，本地入口按原次序调用记录函数。' },
  { name:'设备委托', host:'主机程序', halves:['设备乘法','主机后处理'], log:'主机记录',
    path:['上传 X，W 已驻留','回传 C 并等待读取就绪','主机 C、b'], carry:'设备代码、主机程序，以及数据移动与完成通知的约定',
    rule:'因为加法留在主机，除了那一个日志值，主机还需要整份 C。' }
]
const i = ref(0)
const item = computed(()=>cases[i.value])
</script>
<template>
  <Panel title="同一份计算，三种控制方式">
    <div class="switches"><button v-for="(e,k) in cases" :key="e.name" :aria-pressed="i===k" @click="i=k">{{e.name}}</button></div>
    <div aria-live="polite">
      <div class="sub">发起请求的宿主 · {{item.host}}</div>
      <div class="line">
        <div class="node"><b>{{item.halves[0]}}</b><span class="sub">{{item.path[0]}}</span></div>
        <span class="arrow">→</span>
        <div class="node now"><b>{{item.log}}</b><span class="sub">{{item.path[1]}}</span></div>
        <span class="arrow">→</span>
        <div class="node"><b>{{item.halves[1]}}</b><span class="sub">{{item.path[2]}}</span></div>
      </div>
      <div class="row"><b>需要准备</b><span>{{item.carry}}</span></div>
      <div class="note">{{item.rule}}</div>
    </div>
  </Panel>
</template>
