<script setup>
import { ref, computed } from 'vue'
const yes=ref(true)
const x=ref(120)
const p=computed(()=>Math.min(7,Math.max(-4,x.value)))
</script>

<template>
  <section class="bench">
    <div class="bar"><label>x = {{x}}<input v-model.number="x" type="range" min="-6" max="120" /></label></div>
    <div class="bar"><button v-for="b in [true,false]" :key="String(b)" :aria-pressed="b===yes" @click="yes=b">{{ b ? '走真边' : '走假边' }}</button></div>
    <small>@choose 先限幅，再把 {{p}} 交给 @relay</small>
    <div class="flow"><div :class="{on:yes}">^yes · 入口值 {{p}}<br><small>转交 %v</small></div><div :class="{on:!yes}">^no · 本地值 2<br><small>转交 %s</small></div></div>
    <div class="result" aria-live="polite">^end 的参数 <b>%r = {{yes?p:2}}</b><br><small>{{ p===2?'选到相同结果。只看这次返回分不清两条边。':'两条边传递的都是 i32，数值由实际入边决定。' }}</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.on{outline:2px solid var(--tone)}
</style>
