<script setup>
import {ref,computed} from 'vue'
import data from './samples.js'
import '../circuits/circuit.css'
const choice=ref('two')
const table=computed(()=>data.groups[choice.value])
const kind={new:'新建',merge:'合并',hit:'命中'}
</script>
<template>
<figure class="ckt merge">
  <div class="top">四笔读取 · A、A、B、A <small>表项数 × 每项等待位置</small></div>
  <div class="bar"><button v-for="(label,k) in {two:'2 × 4',one:'1 × 4',single:'2 × 1'}" :key="k" :aria-pressed="choice===k" @click="choice=k">{{label}}</button></div>
  <div class="grid">
    <span>请求</span><span>接纳</span><span>查找</span><span>完成</span>
    <template v-for="(v,i) in table.visits" :key="i">
      <span>{{i}} · {{'AABA'[i]}}</span>
      <b :class="{hot:v.admit!==i}">{{v.admit}}</b>
      <span class="tile">{{kind[v.kind]}}</span><b>{{v.done}}</b>
    </template>
  </div>
  <div class="answer" aria-live="polite">
    <div v-for="m in table.fills" :key="m.line">{{'AB'[m.line]}} 在 {{m.done}} 填完，唤醒编号 {{m.targets.join('、')}}。</div>
    <div v-if="choice==='one'">编号 2 等表项空出，后面的请求也被挡住。</div>
    <div v-if="choice==='single'">编号 1 无处登记，重试到第一次填充结束。</div>
  </div>
</figure>
</template>
<style scoped>.merge .grid{grid-template-columns:repeat(4,1fr);align-items:center}.merge .tile{font-family:inherit}</style>
