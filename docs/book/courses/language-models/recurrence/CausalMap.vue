<script setup>
import {computed,ref} from 'vue'
import './figures.css'
const b=[[1,0],[0,1],[1,1],[1,-1]]
const a=ref(.5), row=ref(3), col=ref(1)
const dot=(i,j)=> b[i][0]*b[j][0]+b[i][1]*b[j][1]
const decay=(i,j)=>i<j?0:[.5,.5,a.value,.5].slice(j+1,i+1).reduce((x,y)=>x*y,1)
const coeff=(i,j)=>dot(i,j)*decay(i,j)
const pick=(i,j)=>{row.value=i;col.value=j}
const fmt=x=>Number(x.toFixed(5))
const total=computed(()=>b.reduce((s,_,j)=>s+(j+1)*coeff(row.value,j),0))
</script>
<template>
  <figure class="rec-figure">
    <strong>选一个位置，查看它对输出的贡献</strong>
    <div>每步 b 与 c 相同，依次为 (1, 0)、(0, 1)、(1, 1)、(1, −1)。</div>
    <label class="range">第 3 步保留率 {{a}}，其余均为 0.5
      <input type="range" min="0" max="1" step=".1" v-model.number="a">
    </label>
    <div class="map">
      <span>M</span><span v-for="j in 4" :key="j">x={{j}}</span>
      <template v-for="(_,i) in b" :key="i">
        <strong>y{{i+1}}</strong>
        <button v-for="(_,j) in b" :key="j" :disabled="j>i"
                :class="{near:i>=2 && j<2}" :aria-pressed="i===row && j===col"
                :aria-label="'第'+(i+1)+'行，第'+(j+1)+'列，系数'+fmt(coeff(i,j))"
                @click="pick(i,j)">{{j>i?'·':fmt(coeff(i,j))}}</button>
      </template>
    </div>
    <div class="summary" aria-live="polite">
      第 {{col+1}} 项 → 第 {{row+1}} 行　内积 {{dot(row,col)}} × 保留率积 {{fmt(decay(row,col))}}
      <div>该项贡献 {{col+1}} × ({{fmt(coeff(row,col))}}) = {{fmt((col+1)*coeff(row,col))}}</div>
      <span class="readout">全行加权和 {{fmt(total)}}</span>
    </div>
    <figcaption>左下四格表示跨过第 2 步边界的作用。把第 3 步保留率调为零，观察哪些项消失，哪些项仍可读到。圆点是未来位置。</figcaption>
  </figure>
</template>
<style scoped>
.map{display:grid;gap:3px;align-items:center;text-align:center;grid-template-columns:1.55rem repeat(4,minmax(0,1fr));font-size:.85rem}
.map button{font-size:clamp(.69rem,2.7vw,.86rem);padding:.55rem 0;letter-spacing:-.025em}
.map button:disabled{background:transparent;color:var(--vp-c-text-2);cursor:default}
</style>
