<script setup>
import {computed,ref} from 'vue'
const r=ref(3), n=ref(5), mode=ref(0)
const cells=computed(()=>[r.value*n.value+r.value,n.value,0][mode.value])
const total=computed(()=>r.value*n.value)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="行间次序决定指数表的最小保留范围">
    <b>第一行刚求完分母，还没有做除法</b>
    <div class="bar"><button v-for="(s,i) in ['整表','一行暂存','重算']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button></div>
    <div class="line"><label>行数 {{r}}<input v-model.number="r" type="range" min="1" max="6"></label><label>列数 {{n}}<input v-model.number="n" type="range" min="1" max="7"></label></div>
    <div class="cells" :style="{'--n':n}"><div v-for="i in total" :key="i" :class="mode===0||mode===1&&i<=n?'on':'dim'">{{mode===0||mode===1&&i<=n?'E':i>n?'·':'×'}}</div></div>
    <small>E 仍保存　× 已丢弃　· 尚未计算</small>
    <div class="stack"><div class="band"><span>指数计算总次数</span><b>{{total*(mode===2?2:1)}}</b></div><div class="band"><span>工作数组有效载荷</span><b>{{4*cells}} 字节</b></div></div>
    <div class="result" aria-live="polite">{{['所有行的指数同时在表中，另计一列行标量。','只为当前行保留指数。下一行将复用这一排。','手里只有行标量，写概率时再从输入取值。'][mode]}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
