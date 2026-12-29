<script setup>
import {ref,computed} from 'vue'
const c=ref(0), a=ref(2), b=ref(1)
const word=['0','1','poison']
const selected=computed(()=>c.value?a.value:b.value)
const left=computed(()=>a.value===2?2:c.value&a.value)
const right=computed(()=>b.value===2?2:(1-c.value)&b.value)
const combined=computed(()=>[left.value,right.value].includes(2)?2:left.value|right.value)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="布尔选择与位运算在 poison 上的差别">
    <b>条件取普通布尔值，两个分量可以是 poison</b>
    <div class="bar">c <button v-for="v in [0,1]" :key="v" :aria-pressed="c===v" @click="c=v">{{v}}</button></div>
    <div class="bar">a <button v-for="(label,v) in word" :key="v" :aria-pressed="a===v" @click="a=v">{{label}}</button></div>
    <div class="bar">b <button v-for="(label,v) in word" :key="v" :aria-pressed="b===v" @click="b=v">{{label}}</button></div>
    <div class="stack">
     <div>select 取 {{c?'a':'b'}}，得到 <b>{{word[selected]}}</b></div>
     <div :class="{edge:selected!==combined}">左侧与为 {{word[left]}}，右侧与为 {{word[right]}}，或得 <b>{{word[combined]}}</b></div>
    </div>
    <div class="result" aria-live="polite">{{selected!==combined?'源有确定结果，改写引入了 poison。':selected===2?'被选中的分量已经是 poison，两式都得到 poison。':'两个分量都确定，普通真值表适用。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
