<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[0.10830697,0.0005616087],[0.10056036,0.0004332062],[0.0300816,0.0021532929],[0.12511373,0.000472525],[0.13050833,0.0005279466],[0.12410172,0.0009390136],[0.13014427,0.0007084139],[0.12321316,0.0005657305],[0.12988879,0.0006266874],[0.13384916,0.000541452],[0.13019769,0.0015467657],[0.13407855,0.0002759223],[0.13757518,0.0007022411],[0.14147703,0.0004044712],[0.1446835,0.0003855771],[0.14295767,0.0003214544],[0.13488996,0.00027075],[0.14283976,0.0003086282],[0.13874207,0.0003982449],[0.14105143,0.0002708175],[0.13685253,0.0004989702],[0.13040946,0.0001819872],[0.12596707,0.0002885833],[0.12438978,0.0001979404],[0.12569079,0.0001644704],[0.11949883,0.0002768466],[0.1315981,0.0002147301],[0.17086093,0.0021690629]]
const layer=ref(2)
const row=computed(()=>data[layer.value])
const pos=(r)=>'translate('+(52+260*r[0]/.18)+','+(201-181*r[1]/.0024)+')'
const rank=computed(()=>1+data.filter(v=>v[1]>row.value[1]).length)
</script>
<template>
<figure class="ker pr-layers">
 <div class="panel">
  <div class="top">单层四位替换怎样影响末位分布<span class="label">横轴为局部误差</span></div>
  <svg viewBox="0 0 342 235" width="100%" role="img" aria-label="28 层的局部误差与末位总变差散点图">
   <g fill="currentColor" font-size="12">
    <g v-for="i in [0,1,2]" :key="i"><line x1="52" x2="312" :y1="201-181*i/2.4" :y2="201-181*i/2.4" stroke="var(--edge)"/><text x="5" :y="205-181*i/2.4">{{(i/1000).toFixed(3)}}</text></g>
    <text x="12" y="25">TV</text>
    <text v-for="i in [0,6,12,18]" :key="i" :x="52+260*i/18" y="224" text-anchor="middle">{{i}}%</text>
    <g v-for="(r,i) in data" :key="'p'+i" :transform="pos(r)" @click="layer=i" style="cursor:pointer">
     <circle :r="layer===i?7:4" :fill="layer===i?'var(--amber)':'var(--ac)'"/>
     <text v-if="[2,10,14,27].includes(i)" x="5" y="-8">{{i}}</text>
    </g>
    <circle :transform="pos(row)" r="9" fill="none" stroke="var(--amber)" stroke-width="2" pointer-events="none"/>
   </g>
  </svg>
  <label class="line">第 {{layer}} 层<input type="range" min="0" max="27" v-model.number="layer"></label>
  <div class="options"><button v-for="j in [2,10,14,27]" :key="j" @click="layer=j" :aria-pressed="layer===j">第 {{j}} 层</button></div>
  <div class="answer" aria-live="polite">第 {{layer}} 层的局部误差 {{(100*row[0]).toFixed(2)}}%，平均总变差 {{row[1].toFixed(6)}}，按总变差从大到小排第 {{rank}}。</div>
 </div>
 <figcaption>拖动滑块查看任意一层。纵轴只用来比较同一诊断批上的单层干预，不能把多层结果沿纵轴相加。</figcaption>
</figure>
</template>
