<script setup>
import {computed,ref} from 'vue'
const seed=ref(0), propagate=ref(false)
const xs=[-8,-3,-9,-4]
const path=computed(()=>{
 const a=[ [NaN,0,-Infinity][seed.value] ]
 xs.forEach(x=>{const y=a[a.length-1];a.push(!propagate.value&&Number.isNaN(y)?x:Math.max(y,x))})
 return a
})
const fmt=x=>x===-Infinity?'−∞':String(x)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="初值与浮点最大值运算的组合">
    <b>以不同的初值从左到右求最大值</b>
    <div class="bar"><button v-for="(s,i) in ['NaN','0','−∞']" :key="s" :aria-pressed="seed===i" @click="seed=i">{{s}}</button></div>
    <div class="bar"><button v-for="b in [false,true]" :key="String(b)" :aria-pressed="propagate===b" @click="propagate=b">{{b?'maximumf':'maxnumf'}}</button></div>
    <div class="cells" style="--n:5"><div v-for="(x,i) in path" :key="i" :class="!i?'dim':x===Math.max(...xs.slice(0,i))?'on':'edge'"><small>{{i?'读 '+xs[i-1]:'初值'}}</small>{{fmt(x)}}</div></div>
    <div class="result" aria-live="polite">最终 {{fmt(path[4])}}。{{path[4]===-3?'四个非空前缀都满足最大值约定。':seed===1?'零压过了所有输入，且不来自这行。':'第一步的 NaN 一直传到最后。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
