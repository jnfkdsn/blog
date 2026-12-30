<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const index=ref(2), mixed=ref(false)
const events=[
 ['甲已绑定','甲同时取得第 7 代和专用代码。'],
 ['乘法完成','甲算出乘积 2，尚未加偏置。'],
 ['完成更新','更新到第 8 代并停用专用代码。甲仍可能执行它。'],
 ['乙先返回','乙通过通用版读到 4 和 10，结果为 14。'],
 ['甲取偏置','甲的计算这时才需要读取偏置。'],
 ['甲已返回','两个调用都已释放自己的引用。']
]
</script>
<template>
  <Diagram title="让甲暂停在乘法与加法之间">
    <div class="switches"><button :aria-pressed="!mixed" @click="mixed=false">沿用入口快照</button><button :aria-pressed="mixed" @click="mixed=true">加法再查当前偏置</button></div>
    <div class="rail">
      <button :disabled="!index" @click="index--">上一步</button>
      <strong>{{index+1}} · {{events[index][0]}}</strong>
      <button :disabled="index===5" @click="index++">下一步</button>
    </div>
    <div class="row"><span>接新请求</span><strong>第 {{index>=2?8:7}} 代 · {{index>=2?'只选通用版':'可选专用版'}}</strong></div>
    <div class="row"><span>甲的调用</span><span :class="{alert:index>=4&&mixed}">{{index===0?'准备读取权重 2':index<4?'乘积 2，等待读偏置':mixed?'2 + 10 = 12，混用两代':'2 + 1 = 3，第 7 代'}}</span></div>
    <div class="row"><span>专用代码</span><span>{{index<2?'表中可见，甲持有引用':index<5?'已摘表，甲仍持有引用':'最后一份引用释放，可以回收'}}</span></div>
    <div class="note" aria-live="polite">{{events[index][1]}}</div>
  </Diagram>
</template>
