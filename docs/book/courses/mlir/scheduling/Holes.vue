<script setup>
import { computed, ref } from 'vue'
const stride=ref(4), span=ref(1)
const used=computed(()=>[0,1,stride.value,stride.value+1])
const takes=computed(()=>used.value.filter(p=>p%span.value===0).length)
const extra=computed(()=>Math.floor((stride.value+1)/span.value)+1-takes.value)
</script>

<template>
  <section class="bench" aria-label="一段等步长切片能取到哪些点">
    <strong>一段等步长切片能取到哪些点</strong>
    <div class="bar">
      <label>两组起点差 {{stride}} <input min="2" max="6" type="range" v-model.number="stride"></label>
      <label>切片步长 {{span}} <input min="1" max="4" type="range" v-model.number="span"></label>
    </div>
    <div v-for="r in [0,1]" :key="r">
      <small>{{r?'从 0 起按步长取到区间末端以内':'消费点要求的位置'}}</small>
      <div class="gridbox" :style="{'--cols':stride+2}">
        <span v-for="p in stride+2" :key="p" :class="(!r?used.includes(p-1):(p-1)%span===0)?(used.includes(p-1)?'pick':'warn'):'muted'">{{p-1}}</span>
      </div>
    </div>
    <div class="result" aria-live="polite">命中 {{takes}} / 4，多取 {{extra}}，漏掉 {{4-takes}}。{{takes===4&&extra===0?'一段正好。':takes===4?'需要解释额外项的代价与安全性。':'有必要位置未覆盖。'}}</div>
  </section>
</template>

<style scoped>
@import './board.css';

</style>
