<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
const cases=[
  ['两次写 t0','t0 ← 11',5,true],
  ['近处是加载','lw t0，未就绪',5,false],
  ['近处写 t1','t1 ← 11',6,true],
  ['近处无效','气泡',null,false]
]
const k=ref(0), both=ref(true)
const match=computed(()=>cases[k.value][2]===5)
const sel=computed(()=>match.value ? (cases[k.value][3]?'M':'停') : both.value?'W':'RF')
const candidates=computed(()=>[
 ['M',cases[k.value][1],match.value?'命中':'不匹配'],
 ['W',both.value?'t0 ← 9':'气泡',both.value?'命中':'不匹配'],
 ['RF','t0 = 2','沿前读出']
])
</script>
<template>
<figure class="ckt choose-value">
 <div class="top">为 t0 选择一个版本 <span class="small">独立测试选择逻辑</span></div>
 <div class="bar"><button v-for="([name],j) in cases" :key="name" :aria-pressed="j===k" @click="k=j">{{name}}</button></div>
 <div class="bar"><label><input type="checkbox" v-model="both">W 有一条写 t0 的指令</label></div>
 <div class="sources">
  <div v-for="([stage,label,test],i) in candidates" :key="stage" :class="{hot:sel===stage||sel==='停'&&i===0}">
    <b>{{stage}}</b><span>{{label}}</span><small>{{test}}</small>
  </div>
 </div>
 <div class="answer" aria-live="polite">{{sel==='停'?'最近的定义在 M。加载结果还没就绪，使用者必须等待。':sel==='M'?'取 M 的 11，较老的值都已被覆盖。':sel==='W'?'M 不写 t0，从 W 得到 9。':'两级都没有待写的 t0，读寄存器堆得到 2。'}}</div>
</figure>
</template>
<style scoped>
.sources{display:grid;gap:4px}
.sources div{display:grid;grid-template-columns:3em 1fr 4.7em;align-items:center;gap:4px;border:1px solid var(--wire);border-radius:6px;padding:6px;background:var(--vp-c-bg)}
.sources div.hot{background:var(--tint);border-color:var(--sel)}
.sources div small{text-align:right}
</style>
