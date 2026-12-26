<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const back=ref(0)
const modes=['只用两条边','加入 z−x ≤ −5','加入 z−x ≤ −6']
const name=['z','y','x']
const messages=[
  '沿 z → y → x 得到 x−z ≤ 5。反方向还没有界。',
  '回到 z 的总权重为 0。若取 z=0，另外两项只能取 y=2 和 x=5。',
  '绕回 z 的总权重为 −1，要求 z−z ≤ −1。图中只显示矛盾的见证，没有可用的闭包。'
]
const cells=computed(()=>{
  const a=[[0,2,Infinity],[Infinity,0,3],[back.value?-4-back.value:Infinity,Infinity,0]]
  for(let k=0;k<3;k++) for(let i=0;i<3;i++) for(let j=0;j<3;j++)
    a[i][j]=Math.min(a[i][j],a[i][k]+a[k][j])
  return a
})
</script>
<template>
  <StudyFigure label="从路径上的差值到循环上的矛盾">
    <div class="controls"><button v-for="(m,i) in modes" :key="m" :aria-pressed="i===back" @click="back=i">{{m}}</button></div>
    <div class="sheet">
      <svg viewBox="0 0 304 118" role="img" aria-label="从 z 到 y 权重 2，从 y 到 x 权重 3，虚线从 z 到 x 权重 5">
        <g fill="none" stroke="currentColor" stroke-width="1.6">
          <path d="M47 57H131l-7 -5m7 5l-7 5 M173 57H257l-7 -5m7 5l-7 5"/>
          <path stroke="var(--ink)" stroke-dasharray="4 3" d="M37 42Q152 -10 267 42"/>
          <path stroke="var(--ink)" d="M259 33L267 42L255 43"/>
          <path v-if="back" stroke="var(--accent)" d="M267 72Q152 124 37 72l11 -1m-11 1l7 9"/>
          <circle v-for="(v,i) in name" :key="v" :cx="26+126*i" cy="57" r="18"/>
        </g>
        <g fill="currentColor" text-anchor="middle" font-size="16">
          <text v-for="(v,i) in name" :key="v" :x="26+126*i" y="62">{{v}}</text>
          <text x="90" y="50">2</text><text x="216" y="50">3</text>
          <text x="152" y="13" fill="var(--ink)">5</text>
          <text v-if="back" x="152" y="115" fill="var(--accent)">{{-4-back}}</text>
        </g>
      </svg>
      <div v-if="back!==2" class="grid">
        <b>行 → 列</b><b v-for="v in name" :key="v">{{v}}</b>
        <template v-for="(r,i) in cells" :key="i">
          <b>{{name[i]}}</b>
          <span v-for="(x,j) in r" :key="j" :class="{value:i===0&&j===2}">{{x===Infinity?'∞':x}}</span>
        </template>
      </div>
      <div v-else class="fail">2 + 3 − 6 = −1</div>
    </div>
    <div aria-live="polite" class="hint">{{messages[back]}}</div>
  </StudyFigure>
</template>
<style scoped>
svg{display:block;width:100%;max-width:390px;margin:auto}
.grid{display:grid;grid-template-columns:1.6fr repeat(3,1fr);text-align:center;max-width:350px;margin:12px auto}
.grid>*{border-bottom:1px solid var(--line);padding:3px}
.fail{text-align:center;color:var(--accent);padding:12px}
</style>
