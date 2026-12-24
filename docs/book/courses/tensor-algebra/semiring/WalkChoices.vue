<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const route=ref(1),mode=ref(0)
const ops=['计数','可达','最小代价','最高分']
const costs=[[],[[2,4],[5,4]],[[9,1]],[[0,8]]]
function reduce(c){
 const v=c.map(([a,b])=>a+b)
 return [v.length, v.length?'真':'假',v.length?Math.min(...v):'∞',v.length?Math.max(...v):'−∞'][mode.value]
}
const total=computed(()=>reduce(costs.flat()))
</script>
<template>
 <figure class="ta-figure">
  <figcaption>从 0 到 2，经过哪一个中点？</figcaption>
  <svg class="road" viewBox="0 0 300 182" role="img" aria-label="从0到1有两条边代价为2和5，1到2为4，0到2为9，2有代价1的自环，0到3为0，3到2为8">
   <defs><marker id="ta-walk-arrow" orient="auto" markerWidth="5" markerHeight="6" refX="4" refY="3"><path d="M0 0 L5 3 L0 6Z" fill="currentColor"/></marker></defs>
   <g v-for="([d,x,y,r,val],n) in [
    ['M23 75 Q37 13 114 19',55,25,1,2],['M38 82 L115 34',83,72,1,5],
    ['M148 33 L224 81',196,46,1,4],['M41 91 H220',127,85,2,9],
    ['M252 82 C300 31 300 150 252 100',275,59,2,1],
    ['M38 101 L115 147',75,143,3,0],['M148 148 L223 102',198,142,3,8]
   ]" :key="n" :class="{on:r===route}">
    <path :d="d" fill="none" stroke="currentColor" marker-end="url(#ta-walk-arrow)"/>
    <text :x="x" :y="y">{{val}}</text>
   </g>
   <g v-for="([x,y],n) in [[22,91],[132,24],[240,91],[132,157]]" :key="n" class="point">
    <circle :cx="x" :cy="y" r="15" :class="{on:n===route}"/><text :x="x" :y="y+5">{{n}}</text>
   </g>
  </svg>
  <div class="ta-bar"><button v-for="(name,n) in ops" :key="name" :aria-pressed="mode===n" @click="mode=n">{{ name }}</button></div>
  <div class="ta-grid" style="--n:4">
   <button v-for="(c,j) in costs" :key="j" :aria-pressed="route===j" @click="route=j"><small>经 {{ j }}</small><br/>{{ reduce(c) }}</button>
  </div>
  <div class="ta-note" aria-live="polite">
    {{route ? '0 → '+route+' → 2，边上的数依次为 '+costs[route].map(p=>'('+p.join(', ')+')').join('、') : '没有从 0 返回 0 的单边。'}}<br/>
    合并全部中点 · {{ops[mode]}} = <b>{{total}}</b>
  </div>
 </figure>
</template>
<style scoped>
.road{display:block;max-width:410px;width:100%;margin:auto;color:var(--vp-c-text-2);font-size:15px;text-anchor:middle}
text{fill:currentColor}
g path{stroke-width:1.5}
g.on{color:var(--ta-accent);font-weight:bold}
g.on path{stroke-width:2.8}
.point circle{fill:var(--vp-c-bg);stroke:currentColor}
.point circle.on{fill:var(--ta-active);stroke:var(--ta-accent);stroke-width:2}
.point text{fill:var(--vp-c-text-1)}
</style>
