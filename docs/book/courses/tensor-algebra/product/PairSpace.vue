<script setup>
import {computed, ref} from 'vue'
import '../unit.css'
const mode=ref(0)
const choices=[
  ['只取左上',[1,0,0,0]],['只取右下',[0,0,0,1]],
  ['两张相加',[1,0,0,1]],['再加两处交叉项',[1,1,1,1]]
]
const z=computed(()=>choices[mode.value][1])
</script>
<template>
  <figure class="ta-figure">
    <figcaption>两张外积表相加，还能用一对向量生成吗？</figcaption>
    <div class="ta-bar"><button v-for="([label],i) in choices" :key="i" @click="mode=i" :aria-pressed="i===mode">{{ label }}</button></div>
    <div class="pair">
      <div class="ta-grid" style="--n:2"><b v-for="(v,i) in z" :key="i" class="ta-cell" :class="i%3?'ta-alt':'ta-hit'">{{ v }}</b></div>
      <div>主对角乘积 {{ z[0] }} × {{ z[3] }} = {{ z[0]*z[3] }}<br>另一条对角线 {{ z[1] }} × {{ z[2] }} = {{ z[1]*z[2] }}</div>
    </div>
    <div class="ta-note" aria-live="polite">{{ ['两边都取 (1, 0)。','两边都取 (0, 1)。','两条对角线的乘积不同，排除单个外积。','两边都取 (1, 1)。把向量各自相加再作外积，多出两个交叉项。'][mode] }}</div>
  </figure>
</template>
<style scoped>
.pair{display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.pair b{min-width:42px;font-size:17px}
</style>
