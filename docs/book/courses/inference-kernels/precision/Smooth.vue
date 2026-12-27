<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data={"0":[[0.0885357,0.0089091,0.088961,0.0889602,0.2020503,0],[0.1114499,0.0096215,0.1119112,0.1119283,0.2478814,0],[0.0601468,0.0094475,0.0608163,0.0608475,0.1128702,8],[0.0450342,0.0160203,0.0478369,0.0478318,0.0999545,194],[0.0463955,0.0337928,0.0573919,0.0574037,0.1559235,805],[0.0546022,0.0794975,0.0966203,0.0966361,0.211928,6709]],"13":[[0.05007,0.0122541,0.0515576,0.0515577,0.1034772,0],[0.1457393,0.0154528,0.1465922,0.1466027,0.3089057,6],[0.0659761,0.0126595,0.0671852,0.06718,0.1355258,10],[0.0393012,0.01584,0.0423784,0.042415,0.0699587,103],[0.0373071,0.025661,0.0453042,0.0453254,0.1090099,1477],[0.0472333,0.0472763,0.0668068,0.0668282,0.2000344,20240]],"27":[[0.0765424,0.0150765,0.0770393,0.0770389,0.0906209,0],[0.095216,0.0245624,0.0988612,0.0988599,0.1611746,0],[0.0610485,0.0094354,0.0618305,0.061782,0.0946673,0],[0.0212021,0.0073983,0.0225032,0.0223781,0.0440447,41],[0.0273578,0.0296745,0.0415484,0.0415809,0.0608967,558],[0.1049769,0.0624129,0.1235632,0.1235469,0.0988522,11151]]}
const layer=ref(13),mode=ref(3)
const choice=['不变换','α = 0','0.25','0.5','0.75','1']
const names=['激活单侧','权重单侧','双侧重放','设备路径','静态激活']
const row=computed(()=>data[layer.value][mode.value])
const rate=x=>(100*x).toFixed(2)+'%'
</script>
<template>
<figure class="ker pr-smooth">
 <div class="panel">
  <div class="top">从原尺度到完全平滑激活<span class="label">下投影 · 相对输出误差</span></div>
  <div class="options"><button v-for="j in [0,13,27]" :key="j" @click="layer=j" :aria-pressed="layer===j">第 {{j}} 层</button></div>
  <div class="options"><button v-for="(x,i) in choice" :key="i" @click="mode=i" :aria-pressed="mode===i">{{x}}</button></div>
  <div class="entry" v-for="(n,i) in names" :key="i"><span>{{n}}</span><div class="strip"><i :style="{width:row[i]*312.5+'%',background:i===4?'var(--amber)':'var(--ac)'}"/></div><b>{{rate(row[i])}}</b></div>
  <div class="answer" aria-live="polite">第 {{layer}} 层有 {{row[5]}} 个输入超出静态范围。双侧动态量化的重放误差从 {{rate(data[layer][0][2])}} 变为 {{rate(row[2])}}。</div>
 </div>
 <figcaption>所有横条以 32% 为满幅。最后一行保留同样的权重编码，改用校准集确定的统一激活步长。</figcaption>
</figure>
</template>
<style scoped>
.entry{display:grid;grid-template-columns:4.5em 1fr 4.5em;gap:8px;align-items:center;margin:9px 0}.entry b{text-align:right}
</style>
