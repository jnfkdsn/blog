<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const order=ref(0)
const steps=computed(()=>{
  let s=0,t=0
  return [[-4,3],[3,-4],[-4,3,2]][order.value].map((a,i,arr)=>{
    s+=a
    t=Math.max(t+a,0)
    return [a,s,i===arr.length-1?Math.max(s,0):'等',t]
  })
})
</script>

<template>
  <Panel title="在部分和上做激活会留下什么">
    <div class="switches">
      <button v-for="(v,i) in ['−4，3','3，−4','−4，3，2']" :key="v" @click="order=i" :aria-pressed="order===i">{{v}}</button>
    </div>
    <div class="boxes" style="--cols:4"><span>本项</span><span>累加</span><span>末尾做</span><span>每步做</span>
      <template v-for="(row,i) in steps" :key="i">
        <span class="node" v-for="(v,j) in row" :key="j" :class="{now:j===2&&v!=='等',alert:j===3&&v!==(i===steps.length-1?row[2]:row[1])}">{{v}}</span>
      </template>
    </div>
    <div class="note" aria-live="polite">{{order===1?'这次最后的数碰巧相同。试试让负项先到。':'第一步过早把负数清零，后续正项失去了要抵消的数。'}}</div>
  </Panel>
</template>
