<script setup>
import {ref,computed} from 'vue'
import '../circuits/circuit.css'
const g=ref(2),r=ref(1)
const lines=computed(()=>Array.from({length:g.value+r.value+1},(_,t)=>[t<=g.value,t===g.value,t===g.value+r.value,t>g.value]))
</script>
<template>
<figure class="ckt">
 <div class="bar"><label>接受前 G = {{g}}<input v-model.number="g" type="range" min="0" max="3"></label></div>
 <div class="bar"><label>接受后 R = {{r}}<input v-model.number="r" type="range" min="0" max="3"></label></div>
 <div class="grid" style="grid-template-columns:repeat(5,1fr)">
  <span v-for="n in ['拍','req','grant','reply','旧 S']" :key="n">{{n}}</span>
  <template v-for="(line,k) in lines" :key="k">
   <b>M{{k+1}}</b><span v-for="(v,j) in line" :key="j" class="tile" :class="{hot:v}">{{+v}}</span>
  </template>
 </div>
 <div class="answer" aria-live="polite">请求保持 {{g+1}} 拍，在 M{{g+1}} 接受。{{r===0?'同拍回应，此时旧 S 仍为 0。':'之后撤下请求，保留 S 等待回应。'}}M 共 {{lines.length}} 拍。</div>
</figure>
</template>
