<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const x=ref(2.5),grid=[0,.5,1,1.5,2,3,4,6]
const choices=computed(()=>{const d=grid.map(v=>Math.abs(x.value-v));return grid.map((v,i)=>i).filter(i=>d[i]===Math.min(...d))})
const id=computed(()=>choices.value.find(i=>!(i%2))??choices.value[0])
</script>
<template>
<figure class="ker pr-floatgrid">
 <div class="panel">
  <div class="top">把实数舍入到 E2M1<span class="label">非负半轴 · 就近取偶</span></div>
  <label class="line">输入 {{ x }}<input type="range" min="0" max="7" step="0.125" v-model.number="x"></label>
  <svg viewBox="0 0 350 78" width="100%" role="img" aria-label="E2M1 数轴，箭头为输入，圆点为可表示数">
   <line x1="12" y1="38" x2="338" y2="38" stroke="var(--edge)"/>
   <g v-for="(v,i) in grid" :key="v" :transform="'translate('+(12+46*v)+',38)'">
    <circle :r="id===i?6:4" :fill="choices.includes(i)?'var(--ac)':'var(--hint)'"/>
    <text y="24" text-anchor="middle" font-size="13" fill="currentColor">{{v}}</text>
   </g>
   <path :transform="'translate('+(12+46*x)+',0)'" d="M-5,17 L5,17 L0,29Z" fill="var(--amber)"/>
  </svg>
  <div class="options"><button v-for="n in [.25,.75,2.5,3.5,5,7]" :key="n" :aria-pressed="x===n" @click="x=n">{{n}}</button></div>
  <div class="answer" aria-live="polite">{{choices.length===2?"正好在中点，末位取偶。":x>6?"超出范围，饱和到端点。":"取最近值。"}}编码 {{id.toString(2).padStart(4,"0")}}，还原为 {{grid[id]}}，绝对误差 {{Math.abs(grid[id]-x)}}。</div>
 </div>
 <figcaption>三角形标记输入，较大的圆点是所选表示。连续改变输入，注意数轴上的间隔怎样变化。</figcaption>
</figure>
</template>
