<script setup>
import { computed, ref } from 'vue'
import '../unit.css'
const last=ref(6)
const value=ref(5)
const square=(x,y)=>(x-4)**2+(x-y)**2
const mean=computed(()=>(4+last.value)/2)
const series=computed(()=>Array.from({length:9},(_,k)=>({x:k+1,e:square(k+1,last.value)})))
</script>
<template>
  <figure class="ta-figure">
    <figcaption>固定输入第 0 格为 5，试填第 2 格</figcaption>
    <div class="ta-bar">
      <span>三条记录</span>
      <button v-for="n in [6,4,8]" :key="n" :aria-pressed="last===n" @click="last=n">4, 5, {{ n }}</button>
    </div>
    <div class="bars">
      <button v-for="p in series" :key="p.x" :aria-pressed="value===p.x"
        :aria-label="'填 '+p.x+'，误差平方和 '+p.e" @click="value=p.x">
        <span class="graph"><small>{{ p.e }}</small><span class="fill" :style="{height:(p.e*1.6)+'px'}" /></span>
        <b>{{ p.x }}</b>
      </button>
    </div>
    <small>横轴为试填的数，柱高表示平方误差之和。点选任意一列。</small>
    <div class="ta-note" aria-live="polite">
      再读出 ({{ value }}, 5, {{ value }})，误差为
      ({{ value }} − 4)² + ({{ value }} − {{ last }})² = {{ square(value,last) }}。<br>
      组内差异贡献 {{ square(mean,last) }}，偏离均值 {{ mean }} 又增加了 {{ 2*(value-mean)**2 }}。
    </div>
  </figure>
</template>
<style scoped>
.bars {display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:3px;margin:12px 0 4px}
.bars button {min-width:0;padding:4px 0}
.graph {height:124px;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;margin-bottom:3px}
.fill {width:60%;background:var(--ta-accent);display:block;border-radius:3px}
button[aria-pressed=true] .fill {background:var(--ta-warm)}
</style>
