<script setup>
import { ref } from 'vue'
import Panel from './Panel.vue'
const active = ref(0)
const routes = [
  ['字节码', 'main · 指令流', 'RunInstrCall', '收到 matmul 事件', '将 %0、%1、%4 传给乘法。VM 解释这一条 call，通知钩子。'],
  ['编译控制程序', 'main · vm_tir_func', '__vmtir__main', '钩子没有收到事件', 'VM 提供上下文和三张表。生成的控制函数里有一条直接调用 matmul 的 LLVM 指令。'],
  ['手写宿主', 'direct · Python', 'mm(x, w, c)', '绕过 VM 入口', '宿主从模块取出计算函数，自行准备目的数组。实验只在 VM 路径上采集调用事件。']
]
</script>
<template>
  <Panel title="同一项乘法 · 调用来自哪里">
    <div class="switches">
      <button v-for="(r,i) in routes" :key="r[0]" :aria-pressed="active===i" @click="active=i">{{r[0]}}</button>
    </div>
    <div aria-live="polite">
      <div class="line">
        <div class="node">{{routes[active][1]}}<span class="sub">请求入口</span></div>
        <span class="arrow">→</span>
        <div class="node" :class="{now:active===0}"><span class="mono">{{routes[active][2]}}</span><span class="sub">组织调用</span></div>
        <span class="arrow">→</span>
        <div class="node">matmul<span class="sub">写出 C</span></div>
      </div>
      <div class="row"><b>VM 插桩</b><span>{{routes[active][3]}}</span></div>
      <div class="note">{{routes[active][4]}}</div>
    </div>
    <span class="sub">三条路径使用相同的输入与权重。图中只画出走到乘法的部分。</span>
  </Panel>
</template>
