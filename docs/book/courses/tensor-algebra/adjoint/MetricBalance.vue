<script setup>
import { computed, ref } from 'vue'
import '../unit.css'
const w=ref(2)
const u=ref(1)
const c=computed(()=>4+u.value*6)
const share=computed(()=>c.value%w.value ? c.value+'/'+w.value : String(c.value/w.value))
</script>
<template>
  <figure class="ta-figure">
    <figcaption>只改变第 2 格的权重 · 观察数组 (4, 5, 6)</figcaption>
    <div role="group" aria-label="输出端" class="ta-bar">输出权重
      <button v-for="n in [1,2]" :key="n" :aria-pressed="u===n" @click="u=n">{{ n }}</button>
    </div>
    <div class="track">
      <span class="ta-hit" :style="{flex:4}">4</span>
      <span class="ta-alt" :style="{flex:6*u}">{{ u }} × 6</span>
    </div>
    <div role="group" aria-label="输入端" class="ta-bar">输入权重
      <button v-for="n in [1,2,3]" :key="n" :aria-pressed="w===n" @click="w=n">{{ n }}</button>
    </div>
    <div class="track">
      <span v-for="n in w" :key="n" class="ta-hit">{{ share }}</span>
    </div>
    <div class="ta-note" aria-live="polite">
      上下两行总量相同，4 + {{ u }} × 6 = {{ c }} = {{ w }} × {{ share }}。<br>
      代表向量为 (5, 0, {{ share }})，第二行每份的大小就是它的第 2 格。
    </div>
  </figure>
</template>
<style scoped>
.track {display:flex;gap:2px;margin:5px 0 16px}
.track span {flex:1;text-align:center;box-shadow:0 0 0 1px inset;padding:6px 0;border-radius:4px}
</style>
