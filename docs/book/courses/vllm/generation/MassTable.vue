<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const asymmetric=ref(false)
const method=ref(0)
const target=computed(()=>asymmetric.value?[24,24,48]:[24,36,36])
// The three accepted terms are each 24/96. Only proposals of A can be rejected.
const extra=computed(()=>target.value.map((n,i)=>{
  if(method.value===0) return n-24
  if(method.value===1) return i===0 ? 0 : n/3
  return n/4
}))
const exact=computed(()=>extra.value.every((x,i)=>x+24===target.value[i]))
function fraction(x) {
  if(!x) return '0'
  let a=x,b=96
  while(b) [a,b]=[b,a%b]
  return (x/a)+'/'+(96/a)
}
const why=computed(()=>{
  if(method.value===2) return 'A 已留足，按目标重抽又给 A 增加了 1/16。'
  if(!asymmetric.value) return 'B 和 C 各缺 1/8。删去 A 再按目标比例分配，这次恰好也能补对。'
  return method.value===1 ? 'B 只靠直接接受就已足额。这里多给 B 的 1/12 全部来自提议 A 的那一行。'
    : 'B 无需补偿。A 被拒绝后，所有的缺口都在 C。'
})
</script>
<template>
<figure class="ve vc gen" data-demo="MassTable">
<div class="controls" aria-label="目标分布">
  <button :aria-pressed="!asymmetric" @click="asymmetric=false">B、C 各 3/8</button>
  <button :aria-pressed="asymmetric" @click="asymmetric=true">B 取 2/8，C 取 4/8</button>
</div>
<div class="controls" aria-label="重采样方法">
  <button v-for="(name,i) in ['按缺口补足','删去 A 再抽','按目标重抽']" :key="name" :aria-pressed="method===i" @click="method=i">{{name}}</button>
</div>
<div aria-live="polite">
  <div class="flow">
    <div v-for="(x,j) in extra" :key="j" :class="['lane',x+24===target[j]?'safe':'warn']">
      <b>{{'ABC'[j]}}</b>　目标 {{ fraction(target[j]) }}　输出 {{ fraction(24+x) }}
      <div class="stack">
        <span style="width:50%;background:var(--teal)"/>
        <span :style="{width:x*100/48+'%',background:x+24===target[j]?'var(--blue)':'var(--warm)'}"/>
      </div>
    </div>
  </div>
  <div class="box"><strong>{{ exact?'分布相符':'分布有偏' }}</strong>　{{why}}</div>
</div>
<figcaption>满宽表示概率 1/2。每个词元直接接受的概率都为 1/4，右段表示重采样补入的概率。切换目标分布时，提议比例与接受率不变。</figcaption>
</figure>
</template>
