<script setup>
import {ref, computed} from 'vue'
import './figures.css'
const cases = [[4,4,54,0],[5,5,54,0.752],[8,4,160,10.778],[4,8,72,8.234],[8,8,162,11.138]]
const choice = ref(1)
const trial = computed(() => cases[choice.value])
const starts = computed(() => [7,8-trial.value[1], Math.max(0,9-trial.value[0]-trial.value[1])])
</script>
<template>
  <figure class="hist-figure">
    <strong>从第二层的位置 7 回看输入</strong>
    <div class="controls" role="group" aria-label="依次选第一层与第二层的窗口宽度">
      <span>窗口宽度</span>
      <button v-for="([a,b],i) in cases" :key="i" :aria-pressed="choice===i" @click="choice=i">{{ a }}、{{ b }}</button>
    </div>
    <div v-for="(name,k) in ['第二层输出','第一层输出','输入位置']" :key="k">
      {{ name }}　{{ k===0 ? '提问处' : '最早可达 '+starts[k] }}
      <div class="strip" style="grid-template-columns:repeat(8,1fr)">
        <span v-for="n in 8" :key="n" class="tile" :class="{on:n-1>=starts[k]}">{{ n-1 }}</span>
      </div>
    </div>
    <div class="summary" aria-live="polite">
      第一条记录{{ starts[2]===0?'可达':'不可达' }}。问这一条的 162 道题中答对 <b>{{ trial[2] }}</b> 道，改动其颜色后最大分数变化为 {{trial[3]}}。
    </div>
    <figcaption>上图按窗口计算可能的依赖。下方的答题结果来自固定权重的实测。八个位置依次是三条记录、四个间隔符和问题。</figcaption>
  </figure>
</template>
