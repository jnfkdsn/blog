<script setup>
import {computed,ref} from 'vue'
import '../unit.css'
const t=ref(1)
const groups=computed(()=>{
  const s=t.value
  return [['普通数组 · 像素值',[1,2,3,4]],
          ['向量的张量积空间 · 两边换基',[1-5*s+4*s*s,2-4*s,3-4*s,4]],
          ['线性算子 · 输入和输出',[1-3*s,2-3*s-3*s*s,3,4+3*s]],
          ['双线性型 · 两边都换输入',[1,2+s,3+s,4+5*s+s*s]]]
})
</script>
<template>
 <figure class="ta-figure">
   <figcaption>同一张表的四种含义。各向量空间都用新基 (1, 0)、(s, 1)</figcaption>
   <div class="ta-bar"><button v-for="n in [0,1,-1,2]" :key="n" :aria-pressed="n===t" @click="t=n">s = {{ n }}</button></div>
   <div class="views" aria-live="polite">
     <div v-for="[title,m] in groups" :key="title">
       <small>{{ title }}</small>
       <div class="ta-grid" style="--n:2"><b class="ta-cell" v-for="(v,i) in m" :key="i" :class="{'ta-hit':i%3===0}">{{ v }}</b></div>
       对角和 {{ m[0]+m[3] }}
     </div>
   </div>
   <div class="ta-note">选 s = 0 看原表。改成斜基后，图像像素仍留在原位。其余三张表里，只有算子的对角和始终为 5。</div>
 </figure>
</template>
<style scoped>
.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.ta-grid{margin:6px 0}
.views small{display:block;min-height:3.3em;line-height:1.65}
</style>
