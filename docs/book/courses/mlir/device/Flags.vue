<script setup>
import { ref, computed } from 'vue'
const e=ref(2)
const phases=['等待空闲','装入并发布','累加并归还']
const row=computed(()=>Math.floor(e.value/3))
const phase=computed(()=>e.value%3)
const msg=computed(()=>phase.value===0?(row.value===2?'等第 0 段释放半区 0。':'使用外层预先发出的空闲通知。'):phase.value===1?'MTE1 完成局部装载，通知 M 可以取数。':(row.value===0?'初始化累加块，':'沿用原来的部分和，')+'计算完后由 M 归还本对半区。')
</script>

<template>
  <section class="bench device-plot" aria-label="两对半区与三段累加">
    <strong>两对半区与三段累加</strong>
    <div class="line"><label>步骤 {{e+1}} / 9<input type="range" v-model.number="e" min="0" max="8"></label></div>
    <div class="cells" style="--n:3"><button v-for="i in [0,1,2]" :key="i" :aria-pressed="row===i" @click="e=i*3">第 {{i}} 段<small>K = {{[64,64,17][i]}}</small></button></div>
    <div class="cells" style="--n:2">
      <span v-for="i in [0,1]" :key="i" :class="{on:i===row%2}">半区 {{i}}<small>EVENT_ID{{i}}</small></span>
    </div>
    <div class="stack"><div v-for="(s,i) in phases" :key="i" :class="{on:i===phase}" class="band">{{s}} <small>{{['M → MTE1','MTE1 → M','M → MTE1'][i]}}</small></div></div>
    <div class="result" aria-live="polite">{{msg}} {{phase===2&&row===2?'三段齐备，外层可以通知 FIX。':''}}</div>
    <small>按一次局部装载的依赖逐段看，实际执行单元可以重叠。</small>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
