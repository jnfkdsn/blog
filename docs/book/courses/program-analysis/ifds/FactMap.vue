<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'

const x=ref(true), y=ref(true), joint=ref(false)
const input=computed(()=>[true,x.value,y.value])
// With both ordinary inputs present, a joint test adds c, not expressible by these arcs.
const arcs=computed(()=>joint.value ? [[0,0],[1,1],[2,2]] : [[0,0],[0,2],[1,1],[1,3]])
const on=(i:number)=>arcs.value.some(([s,t])=>t===i && input.value[s])
const missing=computed(()=>joint.value && x.value && y.value)
const output=['Λ','a','b','c']
const result=computed(()=>output.filter((_,i)=>i>0 && on(i)))
const list=(s:string[])=>s.length ? '{'+s.join(', ')+'}' : '∅'
</script>

<template>
  <StudyFigure label="只算空集和单项，能还原传递吗？">
    <div class="controls">
      <button :aria-pressed="!joint" @click="joint=false">生成 b，a 可产生 c</button>
      <button :aria-pressed="joint" @click="joint=true">a 和 b 同时产生 c</button>
    </div>
    <div class="controls">
      <span>输入</span>
      <button :aria-pressed="x" @click="x=!x">a</button>
      <button :aria-pressed="y" @click="y=!y">b</button>
    </div>
    <div class="sheet">
      <svg viewBox="0 0 278 148" role="img" aria-label="从左边点亮的输入沿边得到右边的输出。Λ 总是点亮。">
        <g v-for="([s,t],i) in arcs" :key="i" :class="{lit:input[s]}">
          <path :d="'M41 '+(19+36*s)+' C140 '+(19+36*s)+' 140 '+(19+36*t)+' 233 '+(19+36*t)" />
          <polygon :points="'230,'+(14+36*t)+' 239,'+(19+36*t)+' 230,'+(24+36*t)"/>
        </g>
        <template v-for="(d,i) in output" :key="d">
          <g v-if="i<3" :class="{lit:input[i]}"><circle cx="26" :cy="19+36*i" r="14"/><text x="26" :y="24+36*i">{{ d }}</text></g>
          <g :class="{lit:on(i)}"><circle cx="254" :cy="19+36*i" r="14"/><text x="254" :y="24+36*i">{{ d }}</text></g>
        </template>
      </svg>
      <div class="pair" aria-live="polite">
        <span>沿边得到 <b>{{ list(result) }}</b></span>
        <span>按定义计算 <b>{{ list(missing ? [...result,'c'] : result) }}</b></span>
      </div>
    </div>
    <div class="hint">{{ missing ? 'c 只在两项同时存在时产生，左边没有任何一个点能独立解释它。' :
      joint ? '现在两个结果相同。把 a 和 b 都选上，检查最后一种输入。' :
      '试着取消 a 和 b。只要控制到达这里，Λ 仍能产生 b。' }}</div>
  </StudyFigure>
</template>

<style scoped>
svg{display:block;width:100%;max-width:345px;margin:auto}
g{color:var(--muted)}g.lit{color:var(--ink)}
circle,path{stroke:currentColor;fill:none;stroke-width:1.3}
path{stroke-dasharray:3 5}.lit path{stroke-width:2.2;stroke-dasharray:none}
.lit circle{fill:var(--wash);stroke-width:2}
polygon,text{fill:currentColor;text-anchor:middle}
.pair{display:flex;justify-content:space-evenly;gap:8px;flex-wrap:wrap;margin-top:10px}
</style>
