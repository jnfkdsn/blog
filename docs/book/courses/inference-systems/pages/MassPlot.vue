<script setup>
import {computed, ref} from 'vue'
import '../performance/panels.css'
const d = ref(1)
const p = computed(() => 1 / (1 + 2 * Math.exp(-d.value)))
</script>

<template>
  <figure class="perf">
    <div class="sheet">
      <label>第二页分数 <b>{{ 1000 + d }}</b>，第一页固定为 1000、1000
        <input v-model.number="d" type="range" min="-6" max="6" aria-label="第二页与第一页的分数差">
      </label>
      <div class="opts">
        <button v-for="n in [-3,0,1,3]" :key="n" @click="d=n" :aria-pressed="d===n">{{ 1000+n }}</button>
      </div>
      <div class="line"><span>第一页 · 输出 2</span><span>第二页 · 输出 8</span></div>
      <div class="bar" aria-hidden="true"><span :style="{width:(1-p)*100+'%'}" /></div>
      <div class="line"><span>概率 {{ (100*(1-p)).toFixed(2) }}%</span><span>{{ (100*p).toFixed(2) }}%</span></div>
      <div class="line"><span>两页平均 5</span><output>全局输出 {{ (2+6*p).toFixed(3) }}</output></div>
    </div>
    <figcaption>蓝绿两段分别表示每一页分到的总概率。把第二页调到 1000，三个位置等权，两页各自得到三分之二与三分之一。</figcaption>
  </figure>
</template>

<style scoped>
.bar{overflow:hidden;display:flex;height:20px;border-radius:4px;background:#188474}
.bar span{background:#5276c4;border-right:1px solid var(--vp-c-bg)}
</style>
