<script setup>
import {computed,ref} from 'vue'
import '../unit.css'
const n=ref(0), samples=[[[1,1],[1,-1]],[[1,1],[1,1]],[[1,0],[0,1]],[[1,0],[3,4]]]
const terms=computed(()=>samples[n.value][0].map((x,j)=>({x,y:samples[n.value][1][j],j})))
const chosen=computed(()=>terms.value.filter(t=>t.x*t.y!==0))
const sum=computed(()=>terms.value.reduce((z,t)=>z+t.x*t.y,0))
</script>
<template>
 <figure class="ta-figure">
  <figcaption>用支撑预测一格实数点积</figcaption>
  <div class="ta-bar"><button v-for="(s,k) in ['抵消','同号','错开','交一格']" :key="k" :aria-pressed="n===k" @click="n=k">{{s}}</button></div>
  <div v-for="t in terms" :key="t.j" class="ta-row">
   <small>j = {{t.j}}</small>
   <span class="ta-cell" :class="{'ta-hit':t.x!==0}">{{t.x}}</span> ×
   <span class="ta-cell" :class="{'ta-hit':t.y!==0}">{{t.y}}</span> =
   <b class="ta-cell" :class="{'ta-alt':chosen.includes(t)}">{{t.x*t.y}}</b>
  </div>
  <div class="ta-note" aria-live="polite">共同中点 {{chosen.length}} 个。{{chosen.length?'列入候选。':'无须列入候选。'}}实际的和为 {{sum}}，{{sum?'属于':'不属于'}}结果的支撑。</div>
 </figure>
</template>
