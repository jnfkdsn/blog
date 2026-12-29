<script setup>
import {ref,computed} from 'vue'
const last=ref(2), wrong=ref(false)
const a=computed(()=>1/Math.max(1,last.value))
const b=computed(()=>last.value*a.value)
const d=computed(()=>2*a.value+b.value)
const old=computed(()=>[2,4].map(x=>x*(wrong.value?1:a.value)))
const u=computed(()=>old.value.map((x,i)=>x+b.value*[4,-1][i]))
function show(row){return '('+row.map(x=>+x.toFixed(4)).join(', ')+')'}
</script>

<template>
  <section class="bench device-plot domain study" aria-label="检查最大值变化时旧分母与向量分子的共同缩放">
    <b>新键的分数怎样改变前两个键的贡献</b>
    <div class="bar"><button v-for="(x,i) in [.5,1,2,4]" :key="x" :aria-pressed="last===x" @click="last=x">{{['−ln 2','0','ln 2','ln 4'][i]}}</button></div>
    <label><input type="checkbox" v-model="wrong">故意漏掉旧分子的缩放</label>
    <div class="stack">
    <div class="band"><small>两个基准的系数</small><span>α = {{a}}　β = {{b}}</span></div>
    <div class="band" :class="wrong&&a!==1?'edge':''"><small>旧量换算后</small><span>{{2*a}}，{{show(old)}}</span></div>
    <div class="band"><small>新键贡献</small><span>{{b}}，{{show([4*b,-b])}}</span></div>
    <div class="band"><small>分母与向量分子</small><b>{{d}}，{{show(u)}}</b></div>
    </div>
    <div class="result" aria-live="polite">输出 {{show(u.map(x=>x/d))}}。{{wrong?(a===1?'α 恰好为 1，漏乘也看不出差别。':'旧分子仍按旧最大值计量。'):'分子和分母的权重一致。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
