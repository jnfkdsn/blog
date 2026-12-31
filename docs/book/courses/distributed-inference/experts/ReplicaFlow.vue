<script setup>
import "./experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["两位共用两卡","上限放宽到 7","对调 B 与 C"]
const data=computed(()=>[
 [[6,0,0,0],[1,5,0,0],[0,0,2,2]],
 [[7,0,0,0],[0,7,0,0],[0,0,2,2]],
 [[3,3,0,0],[4,0,2,0],[0,4,0,2]]
][pick.value])
const slots=computed(()=>pick.value===2?['AB','AC','BD']:['AB','AB','CD'])
</script>

<template>
  <figure class="di cp ep" data-demo="ReplicaFlow">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>
    <div class="note">待分配 · A 7，B 7，C 2，D 2</div>
    <div v-for="(row,i) in data" :key="i" class="state">
      <div class="tally"><b>卡 {{i}} · {{slots[i]}}</b> {{row.reduce((a,b)=>a+b,0)}} / {{pick===1?7:6}}</div>
      <div class="cells" style="--n:4">
        <span v-for="(n,j) in row" :key="j" :class="{on:n>0}">{{'ABCD'[j]}} {{slots[i].includes('ABCD'[j])?n:'—'}}</span>
      </div>
    </div>
    <div class="readout" aria-live="polite">{{['B 还差 2 项。卡 2 有余量，却没有 B。','可行，最忙卡 7 项。','可行，最忙卡 6 项。两位热点能用三张卡。'][pick]}}</div>
    <figcaption>格内是分到某卡的整数任务数。破折号表示该卡没有对应的权重，零表示有权重但本次未使用。</figcaption>
  </figure>
</template>
