<script setup>
import { ref } from 'vue'
const path = ref(2)
const names=['只看目标','只看操作','实际交付']
const steps=[
 [['附着目标','gpu.module 带 #nvvm.target'],['停在 GPU 方言','主体仍可见 gpu.barrier']],
 [['转换设备操作','nvvm.read.ptx.sreg.tid.x'],['停在 NVVM','可定位 nvvm.barrier0 与共享地址']],
 [['完整预设管线','gpu.binary 中保存 PTX'],['翻译宿主模块','LLVM 全局常量持有 PTX'],['链接并启动','将这份文本传给驱动 JIT']]
]
</script>

<template>
  <section class="bench device-plot" aria-label="从抽离结果出发的三条路径">
    <strong>从抽离结果出发的三条路径</strong>
    <div class="bar"><button v-for="(s,k) in names" :key="s" @click="path=k" :aria-pressed="path===k">{{s}}</button></div>
    <div class="stack"><div class="band">共同输入<small>exchange-outlined.mlir</small></div>
    <div class="band" v-for="([a,b],k) in steps[path]" :key="a" :class="{on:k===steps[path].length-1}">↓ {{a}}<small>{{b}}</small></div>
    </div>
    <div class="result" aria-live="polite">{{path===2?'另把同一份 PTX 交给 ptxas，只检查离线组装。生成的 cubin 没有接回这条路径。':'这份输出用于观察，不作为预设管线的输入。'}}</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
