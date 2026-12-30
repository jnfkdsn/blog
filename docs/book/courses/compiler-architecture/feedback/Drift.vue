<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const place=ref(63), reverse=ref(false), batch=ref(100)
const h=computed(()=>reverse.value?0:place.value)
const prices=computed(()=>[
 ['通用',120,320],['提升 A',600,reverse.value?632:136],['跟踪 A',300,h.value+20+8*(63-h.value)]
].map(([name,cost,one])=>({name,cost,one,total:cost+one*batch.value})))
const limit=computed(()=>Math.max(...prices.value.map(p=>p.total)))
const best=computed(()=>Math.min(...prices.value.map(p=>p.total)))
</script>
<template>
  <Diagram title="把 B 提前，哪份代码失去更多执行机会">
    <div class="switches">
      <button :aria-pressed="!reverse&&place===63" @click="reverse=false;place=63">末项 B</button>
      <button :aria-pressed="!reverse&&place===0" @click="reverse=false;place=0">首项 B</button>
      <button :aria-pressed="reverse" @click="reverse=true">63 个 B，末项 A</button>
    </div>
    <div v-if="!reverse"><label>B 的下标 {{place}} <input type="range" v-model.number="place" min="0" max="63"></label></div>
    <label>相同请求 {{batch}} 条 <input type="range" v-model.number="batch" min="1" max="100"></label>
    <div class="sub">总费用 = 构建 + 每条执行 × 请求数，按假设的时间单位计算。</div>
    <div v-for="x in prices" :key="x.name" class="row">
      <strong>{{x.name}}</strong>
      <div>{{x.cost}} + {{x.one}} × {{batch}} = <strong>{{x.total}}</strong>
        <div class="track"><i :class="{first:x.total===best}" :style="{width:x.total/limit*100+'%'}"></i></div>
      </div>
    </div>
    <div class="note" aria-live="polite">每条请求开头连续命中 {{h}} 次。{{prices.filter(p=>p.total===best).map(p=>p.name).join(' 与 ')}} 的整批估算最低。</div>
  </Diagram>
</template>
