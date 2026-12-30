<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const mode=ref(1), slot=ref(1)
const names=['C','b','Y']
const host=['a','bias','out']
const shape=['[2,5]','[5]','[2,5]']
const dev=['dc','db','dy']
</script>
<template>
  <Diagram title="三个形参都写作指针，第一层解引用拿到什么">
    <div class="switches">
      <button v-for="(s,n) in ['CPU 包装','GPU 启动']" :key="s" :aria-pressed="n===mode" @click="mode=n">{{s}}</button>
    </div>
    <div class="switches">
      <button v-for="(name,n) in names" :key="name" :aria-pressed="n===slot" @click="slot=n">参数 {{n}} · {{name}}</button>
    </div>
    <div class="line">
      <span class="node mono">&amp;{{mode?dev[slot]:host[slot]}}</span>
      <span class="arrow">→</span>
      <span class="node now">{{mode?'设备地址值':'描述符'}}<small class="sub">{{mode?'主机变量 '+dev[slot]:'内有 data、尺寸与步长'}}</small></span>
      <span class="arrow">→</span>
      <span class="node">{{names[slot]}} {{shape[slot]}}<small class="sub">{{mode?'设备内存':'主机内存'}}</small></span>
    </div>
    <div class="note" aria-live="polite">{{mode?'驱动从主机参数槽复制一个设备指针值。内核按编译时的形状计算地址。':'包装函数从描述符读出各个字段，展开后调用内部函数。'}}</div>
  </Diagram>
</template>
