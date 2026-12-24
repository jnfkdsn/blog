<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const choices=['ii->i','ii->','ij->','ij->i']
const which=ref(0),i=ref(1)
const output=computed(()=>[0,3].includes(which.value))
const groups=computed(()=>[0,1,2].map(r=>[0,1,2].filter(c=>which.value>=2||r===c).map(c=>1+3*r+c)))
const terms=computed(()=>output.value?groups.value[i.value]:groups.value.flat())
const sum=arr=>arr.reduce((a,b)=>a+b,0)
</script>
<template>
 <figure class="ta-figure">
  <figcaption>一格输出取用了哪些数？</figcaption>
  <div class="ta-bar">
   <button v-for="(s,k) in choices" :key="s" :aria-pressed="which===k" @click="which=k">{{ s }}</button>
  </div>
  <div class="ta-grid" style="--n:3">
   <span v-for="n in 9" :key="n" class="ta-cell" :class="{'ta-hit':terms.includes(n)}">{{ n }}</span>
  </div>
  <div v-if="output" class="ta-bar">选输出格
   <button v-for="(row,r) in groups" :key="r" :aria-pressed="i===r" @click="i=r">i={{ r }} · {{ sum(row) }}</button>
  </div>
  <div class="ta-note" aria-live="polite">{{ output ? '输出 ['+i+']' : '标量' }} = {{ terms.join(' + ') }}<template v-if="terms.length>1"> = {{ sum(terms) }}</template></div>
 </figure>
</template>
