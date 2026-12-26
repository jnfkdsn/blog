<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const radii = [2,1,.5,.25,.125]
const i = ref(0)
const r = computed(()=>radii[i.value])
</script>
<template>
<StudyFigure label="开区间 · 同一个半径，两种具体化">
  <div class="controls">
    <button :disabled="i===0" @click="i--">半径加倍</button>
    <button :disabled="i===4" @click="i++">半径减半</button>
    <b>半径 {{r}}</b>
  </div>
  <svg viewBox="0 0 320 135" role="img" aria-label="上方为开区间包含的实数，下方标出同一开区间内的整数，空心端点不包含在内">
    <g stroke="var(--muted)">
      <path d="M24 37H296 M24 97H296" />
      <path v-for="x in [-2,-1,0,1,2]" :key="x" :d="'M'+(160+x*60)+' 32v10m0 50v10'"/>
    </g>
    <path :d="'M'+(160-r*60)+' 37h'+(r*120)" stroke="var(--ink)" stroke-width="5"/>
    <g v-for="s in [-1,1]" :key="s">
      <circle :cx="160+s*60*r" cy="37" r="4" fill="var(--vp-c-bg)" stroke="var(--ink)" stroke-width="2"/>
    </g>
    <g v-for="x in [-2,-1,0,1,2]" :key="x" text-anchor="middle">
      <circle v-if="Math.abs(x)<r" :cx="160+x*60" cy="97" r="6" fill="var(--ink)" />
      <text :x="160+x*60" y="121">{{x}}</text>
    </g>
    <text x="18" y="17">实数</text><text x="18" y="77">整数</text>
  </svg>
  <div class="sheet" aria-live="polite">实数　(−{{r}}, {{r}})，仍含 {{r/2}}<br/>整数　<b class="value">{{i ? '{0}' : '{−1, 0, 1}'}}</b></div>
  <div class="hint">图只列出五档半径。实数开区间可以继续缩小，永远还包含正数。</div>
</StudyFigure>
</template>
<style scoped>
svg{display:block;width:min(100%,450px);margin:12px auto;fill:currentColor;font-size:14px}
</style>
