<script setup>
import {computed,ref} from "vue"
import "../capture/panels.css"
import events from '../../../../../examples/inference-optimization/results/partition/replay.json'
const modes=['整段编译','指定切口','一次重放','分两次重放']
const i=ref(2)
const result=computed(()=>events.data.runs[i.value===2?'joined':'separate'])
const note=['编译器可以在一次内核调用中重算残差。','外层程序依次调用两个子模块，残差张量必须交付。','一张设备图记录了两个内核。重放时不用再运行两个 Python 子模块。','左图写完残差后，右图按同一条流的顺序读取。']
</script>
<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">同一个残差归一化程序的三种边界</div>
    <div class="controls"><button type="button" v-for="(label,j) in modes" :key="label" :aria-pressed="i===j" @click="i=j">{{ label }}</button></div>
    <div class="canvas">
  <div class="note">前端交付 1 次</div><div class="stepbar"><span class="fx">加残差 → 归一化 → 乘增益 → 转类型</span></div>
  <div class="note">编译分区 {{ i ? 2 : 1 }} 个</div>
  <div class="stepbar"><span v-if="!i" class="yes">归约与输出</span>
    <template v-else><span class="yes">加残差</span><span>r</span><span class="yes">归一化到输出</span></template></div>
  <div class="note">{{i < 2?'直接启动内核':'cudaGraphLaunch × '+result.submits.length}}</div>
  <div class="stepbar"><span v-if="!i">融合核</span><span v-else-if="i===2" class="yes">逐点核　→　归约核</span>
  <template v-else><span :class="{yes:i===3}">逐点核</span><span :class="{yes:i===3}">归约核</span></template></div>
</div><div class="result" aria-live="polite">{{note[i]}}</div>
  </div>
  <figcaption>前两个选项改变后端分区。后两个固定同一对已编译的子模块，改变设备记录范围。条形宽度不表示耗时。</figcaption>
</figure>
</template>
<style scoped>
.runfig .stepbar .fx {flex:1 1 auto;min-width:0;text-wrap:balance}
</style>
