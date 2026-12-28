<script setup>
import {ref,computed} from 'vue'
const row=ref(0), pos=[0,2,2,3], col=[0,3,1], val=[2,-1,4]
const used=p=>pos[row.value]<=p && p<pos[row.value+1]
const slots=computed(()=>col.map((_,p)=>p).filter(used))
const at=j=>slots.value.find(p=>col[p]===j)
</script>

<template>
  <section class="bench device-plot domain" aria-label="用两个位置端点找回 CSR 的一行">
    <strong>按行选择，观察半开区间</strong>
    <div class="bar"><button v-for="n in [0,1,2]" :key="n" :aria-pressed="row===n" @click="row=n">第 {{n}} 行</button></div>
    <div class="cap">pos <b>[{{pos[row]}}, {{pos[row+1]}})</b></div>
    <div class="cells" style="--n:4"><span v-for="(v,n) in pos" :key="n" :class="{on:n===row||n===row+1}"><small>pos[{{n}}]</small>{{v}}</span></div>
    <small>槽号 → 列坐标和数值</small>
    <div class="cells"><span v-for="(j,p) in col" :key="p" :class="{on:used(p)}"><small>槽 {{p}}</small>列 {{j}}<b>值 {{val[p]}}</b></span></div>
    <div class="cap">还原第 {{row}} 行<small>虚框为缺项</small></div>
    <div class="cells" style="--n:5"><span v-for="j in 5" :key="j" :class="at(j-1)==null?'empty':'on'"><small>列 {{j-1}}</small>{{val[at(j-1)]??0}}</span></div>
    <div class="result" aria-live="polite">{{slots.length?'取槽 '+slots.join(' 和 ')+'，共 '+slots.length+' 项。':'两个端点都是 2。这一行不读取任何槽，槽 2 留给下一行。'}}</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
