<script setup lang="ts">
import {computed, ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const choices=['⊥','1','2','7','⊤']
const a=ref('1'), b=ref('2')
const answer=computed(()=>a.value==='⊥'||a.value===b.value?b.value:b.value==='⊥'?a.value:'⊤')
const positions=[[145,176],[48,100],[145,100],[242,100],[145,24]]
function above(x:string, y:string) {return x===y||x==='⊤'||y==='⊥'}
</script>
<template>
  <StudyFigure label="平坦常量格 · 两条入边的合流">
    <div class="controls">
      <b>左路</b>
      <button v-for="x of choices" :key="x" :aria-pressed="x===a" @click="a=x">{{x}}</button>
    </div>
    <div class="controls">
      <b>右路</b>
      <button v-for="x of choices" :key="x" :aria-pressed="x===b" @click="b=x">{{x}}</button>
    </div>
    <svg viewBox="-9 0 308 200" role="img" aria-label="底在下，所有常量互不可比，顶在上。双圈表示最小共同上界。">
      <path d="M145 176L48 100L145 24L242 100Z M145 176V24" fill="none" stroke="var(--muted)"/>
      <g v-for="(v,i) in choices" :key="v" :transform="'translate('+positions[i].join(' ')+')'">
        <circle v-if="v===answer" r="22" fill="none" stroke="var(--ink)" stroke-width="2"/>
        <circle r="17" fill="var(--vp-c-bg)" :stroke="v===answer?'var(--ink)':'var(--muted)'"/>
        <text y="6" text-anchor="middle">{{v}}</text>
        <text x="25" y="5" class="mark">{{v===a&&v===b?'左右':v===a?'左':v===b?'右':''}}</text>
      </g>
    </svg>
    <div aria-live="polite" class="sheet">
      共同上界　{{choices.filter(x=>above(x,a)&&above(x,b)).join('、')}}<br/>
      <b class="value">最小上界　{{a}} ⊔ {{b}} = {{answer}}</b>
    </div>
    <div class="hint">图中只列出三个常量。双圈标出合流结果。⊥ 表示没有贡献，⊤ 表示允许任意值。</div>
  </StudyFigure>
</template>
<style scoped>
svg{display:block;margin:14px auto;width:min(100%,336px);fill:currentColor;font-size:18px}
.mark{font-size:13px;fill:var(--ink)}
.controls button{min-width:33px;padding:6px 8px}
</style>
