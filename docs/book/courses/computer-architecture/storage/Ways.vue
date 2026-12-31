<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
const patterns=[[0,4,0,4],[0,5,0,5],[2,0,4,2]]
const selected=ref(0), step=ref(4)
const rows=computed(()=>[1,2,4].map(e=>{
  const groups=Array.from({length:4/e},()=>[])
  const decisions=patterns[selected.value].slice(0,step.value).map(q=>{
    const g=groups[q%groups.length],hit=g.includes(q)
    if(hit)g.splice(g.indexOf(q),1)
    g.unshift(q)
    if(g.length>e)g.pop()
    return hit?'中':'失'
  })
  return {e,groups,decisions}
}))
</script>
<template>
<figure class="ckt ways">
  <div class="top">同样四个位置，改变每组路数</div>
  <div class="bar"><button v-for="(p,j) in patterns" :key="j" :aria-pressed="selected===j" @click="selected=j">{{p.join(' → ')}}</button></div>
  <div class="bar"><label>读完第 {{step}} 项<input type="range" min="1" max="4" v-model.number="step"></label></div>
  <div v-for="r in rows" :key="r.e">
    <div class="top">{{r.e}} 路 <span>{{r.decisions.join('　')}}</span></div>
    <div class="groups">
      <div v-for="(group,i) in r.groups" :key="i" :style="{gridColumn:'span '+r.e}" class="tile" :class="{hot:group.includes(patterns[selected][step-1])}">
        <small>组 {{i}}</small><strong>{{Array.from({length:r.e},(_,j)=>group[j]??'–').join('　')}}</strong>
      </div>
    </div>
  </div>
  <div class="small">数字为相对块号。每组从左到右按新近程度排列，浅色标出本次选中的组。“中”表示命中，“失”表示未命中。</div>
</figure>
</template>
<style scoped>.groups{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-bottom:12px}.groups small{font-size:12px}</style>
