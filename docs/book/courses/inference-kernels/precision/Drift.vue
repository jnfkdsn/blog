<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[0,0,0.000402757],[33390,472,0.000437958],[195754,670,0.000500096],[558428,734,0.00042992],[646295,750,0.00043783],[1336284,762,0.00044326],[1501383,772,0.000448561],[1703306,771,0.000441134],[1997848,765,0.000440194],[2018301,773,0.000443608],[2212130,775,0.000428396],[2266565,774,0.000439593],[2282262,758,0.000444918],[2204127,775,0.000445476],[2238074,764,0.000449342],[2143365,775,0.000443941],[1937048,766,0.000439568],[1539845,765,0.000452966],[1322368,765,0.000436694],[1106274,767,0.000437143],[840023,768,0.000431262],[731404,775,0.000421107],[658296,766,0.000415305],[656805,744,0.000424965],[689131,763,0.000391501],[647541,774,0.000387944],[597004,731,0.000380558],[287347,773,0.000508635]]
const layer=ref(1)
const row=computed(()=>data[layer.value])
const pct=x=>(100*x).toFixed(3)+'%'
</script>
<template>
<figure class="ker pr-drift">
 <div class="panel">
  <div class="top">两条前向经过同一个下投影<span class="label">第 4931 批 · 8 条提示</span></div>
  <div class="chart"><div v-for="(r,i) in data" :key="i" :class="{picked:i===layer}"><span :style="{height:r[0]/4767744*100+'%'}"/></div></div>
  <div class="line label"><span>第 0 层</span><span>不同的激活码占比</span><span>第 27 层</span></div>
  <label class="line">第 {{layer}} 层<input type="range" min="0" max="27" v-model.number="layer"></label>
  <div class="options"><button v-for="j in [0,1,13,27]" :key="j" :aria-pressed="layer===j" @click="layer=j">第 {{j}} 层</button></div>
  <div class="metrics"><span>码值改变<b>{{row[0]}}</b>共 4 767 744 项</span><span>步长改变<b>{{row[1]}}</b>共 776 行</span><span>同码输出偏差<b>{{pct(row[2])}}</b>固定当前输入</span></div>
  <div class="answer" aria-live="polite">第 {{layer}} 层有 {{pct(row[0]/4767744)}} 的激活码不同。{{layer===0?"第一层的输入码一致，输出已不同。":"两条路径的输入各自由前面所有层计算得到。"}}</div>
 </div>
 <figcaption>满高代表 100%。码与步长对比来自两条独立执行的路径。同码偏差只对该层额外重算，参照是同码还原后的 FP16 乘积。</figcaption>
</figure>
</template>
<style scoped>
.chart{height:114px;display:flex;gap:2px;border-bottom:1px solid var(--edge)}.chart div{flex:1;display:flex;align-items:flex-end;background:var(--vp-c-bg-soft)}.chart span{width:100%;background:var(--ac)}.chart .picked{background:var(--warm);outline:1px solid var(--amber)}.picked span{background:var(--amber)}
</style>
