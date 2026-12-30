<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const choice=ref(1), expose=ref(false)
const names=['直接生成','调用乘法库','委托整个区域']
const fields=computed(()=>[
  ['循环、存储与启动序列','乘法内部的线程安排','区域内部的布局和执行次序'][choice.value],
  ['编译器生成两个写出口，或保留独立的乘积缓冲','保留库写出的 C，另给后处理准备 Y','当前委托接口只返回 Y，必须换实现或另行计算 C'][choice.value]
])
</script>
<template>
  <Diagram title="沿同一张图移动接管边界">
    <div class="switches">
      <button v-for="(s,i) in names" :key="s" :aria-pressed="i===choice" @click="choice=i">{{s}}</button>
    </div>
    <div class="plan">
      <span>输入</span><span>乘积</span><span>加偏置</span><span>激活</span>
      <span>X, W</span><b class="node" :class="{now:choice}">C</b>
      <b class="node" :class="{now:choice===2}">C+b</b><b class="node" :class="{now:choice===2}">Y</b>
      <span :style="{gridColumn:choice===1?'2':'2 / 5'}" :class="choice?'mark':'sub'">{{['编译器','库','委托区域'][choice]}}</span>
      <span v-if="choice===1" style="grid-column:3/5" class="sub">编译器</span>
    </div>
    <div class="row"><strong>{{choice?'接管方':'编译器'}}决定</strong><span>{{fields[0]}}</span></div>
    <div class="switches">
      <button v-for="(s,i) in ['只返回 Y','还要 C']" :key="s" :aria-pressed="!!i===expose" @click="expose=!!i">{{s}}</button>
    </div>
    <div aria-live="polite" :class="['note',{alert:choice===2&&expose}]">{{expose?fields[1]:'三种接口都能表达所需的输出。接下来还要检验数值与运行条件。'}}</div>
  </Diagram>
</template>
<style scoped>
.plan{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));text-align:center;align-items:center;gap:5px;margin:0 0 12px}
.plan span{padding:4px 0;font-size:.88rem}
</style>
