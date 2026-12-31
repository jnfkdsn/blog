<script setup>
import {computed,ref} from 'vue'
import '../circuits/circuit.css'
const dep=ref(1), jump=ref(true)
const cases=['输入早已就绪','紧跟算术','紧跟加载']
const rows=computed(()=>['X','D'].map((stage,k)=>{
  const ideal=4-k, at=Math.max(ideal,3+dep.value), wait=at-ideal
  const discard=jump.value?2-k:0
  return {stage,at,wait,discard,delay:wait+discard}
}))
</script>
<template>
<figure class="ckt decision">
  <div class="bar"><button v-for="(c,i) in cases" :key="i" :aria-pressed="dep===i" @click="dep=i">{{c}}</button></div>
  <div class="bar"><label><input v-model="jump" type="checkbox">跳往另一地址</label></div>
  <div class="grid">
    <span>比较级</span><b>X</b><b>D</b>
    <template v-for="[key,label] in [['at','判定拍'],['wait','等输入'],['discard','错路位置'],['delay','后继推迟']]" :key="key">
      <span>{{label}}</span><span v-for="r in rows" :key="r.stage" class="tile" :class="{hot:key==='delay'}">{{r[key]}}</span>
    </template>
  </div>
  <div class="answer" aria-live="polite">若没有控制或数据等待，正确后继在第 5 拍进入 X。按这两种方案，它分别在第 {{5+rows[0].delay}} 拍和第 {{5+rows[1].delay}} 拍进入。</div>
  <div class="small">假定前一条在第 3 拍进入 X。两种实现都能从 M、W 向比较级供数。D 判定后分支仍走完后续各级。</div>
</figure>
</template>
<style scoped>.decision .grid{grid-template-columns:1.35fr 1fr 1fr;align-items:center}.decision .small{margin-top:10px}</style>
