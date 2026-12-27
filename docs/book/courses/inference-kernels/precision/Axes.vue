<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data={"0":[[0.0865327,0.1626242,0.1346676],[0.2724562,0,0.2597016],[0.1817823,0.6519036,1.112639],[0.4901244,0,0.4072169]],"13":[[0.2464022,0.2160839,0.2373471],[0.4356317,0,0.8505092],[0.4710542,0.4507151,0.5707105],[0.4683467,0,0.2432053]],"27":[[0.1390718,0.0683361,0.1974756],[0.3332905,0,0.7866279],[0.6722232,0.4348826,1.6792812],[0.4199594,0,0.3441706]]}
const layer=ref(13),value=ref(1)
const metric=['历史相对误差','分布总变差','输出相对误差']
const row=computed(()=>[data[layer.value][value.value],data[layer.value][2+value.value]])
const show=(v,i)=>i===1?v.toFixed(3):(100*v).toFixed(2)+'%'
</script>
<template>
<figure class="ker pr-axes">
 <div class="panel">
  <div class="top">同一个查询读取不同版本的历史<span class="label">每次只替换一种张量</span></div>
  <div class="options"><button v-for="j in [0,13,27]" :key="j" :aria-pressed="layer===j" @click="layer=j">第 {{j}} 层</button></div>
  <div class="options"><button v-for="(s,j) in ['换键 K','换值 V']" :key="j" :aria-pressed="value===j" @click="value=j">{{s}}</button></div>
  <div class="band" v-for="(v,j) in row" :key="j"><b>{{j?'固定位置，跨通道':'固定通道，跨时间'}}</b>
   <div class="pair" v-for="(n,i) in metric" :key="n"><span>{{n}}</span><div class="strip"><i :style="{width:(100*v[i]/(i===2?1.7:1))+'%',background:j?'var(--amber)':'var(--ac)'}"/></div><b>{{show(v[i],i)}}</b></div>
  </div>
  <div class="answer" aria-live="polite">{{ row[0][0]<row[1][0]?"跨时间":"跨通道" }}分组的历史误差较小。按输出误差比较，{{row[0][2]<row[1][2]?"跨时间":"跨通道"}}分组更小。</div>
 </div>
 <figcaption>同一指标的两条横条共用刻度。输出相对误差可超过 100%，以 170% 为满幅。分布指注意力在 96 个位置上的概率。</figcaption>
</figure>
</template>
<style scoped>
.band{margin:14px 0}.pair{display:grid;grid-template-columns:6.6em 1fr 4.5em;gap:6px;align-items:center;font-size:13px;margin:7px 0}.pair b{text-align:right}
</style>
