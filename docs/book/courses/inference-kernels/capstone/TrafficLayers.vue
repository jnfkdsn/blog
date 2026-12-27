<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[3073,"auto",48,12.6484375,13.207775115966797,0.024585723876953125,1.9855194091796875,0.6066741943359375,92.648],[3073,"six",184,12.6484375,13.55242919921875,0.08007431030273438,2.157012939453125,0.3652496337890625,30.1213],[6145,"auto",48,24.6484375,25.83318328857422,0.0246124267578125,3.808563232421875,1.161712646484375,182.4427],[6145,"six",184,24.6484375,26.061077117919922,0.08019256591796875,7.91827392578125,2.5312347412109375,42.0887],[12289,"auto",48,48.6484375,50.950340270996094,0.348175048828125,50.03886413574219,4.2723541259765625,387.5687],[12289,"six",184,48.6484375,50.33112335205078,0.084228515625,49.91302490234375,3.5292510986328125,362.1807]]
const n=ref(0),m=ref(0)
const r=computed(()=>data[2*n.value+m.value])
</script>
<template>
<figure class="ker cs-trafficlayers">
 <div class="panel">
  <div class="top">一次注意力调用经过的不同接口<span class="label">MiB · 平均每次</span></div>
  <div class="options"><button v-for="(s,i) in [3073,6145,12289]" :aria-pressed="n===i" @click="n=i">{{s}}</button></div>
<div class="options"><button v-for="(s,i) in ['默认','长历史分六段']" :aria-pressed="m===i" @click="m=i">{{s}}</button></div>
<div v-for="(s,i) in ['有效 KV','L2 读','L2 写','显存读','显存写']" :key="s"><div class="line"><span>{{s}}</span><b>{{r[3+i].toFixed(2)}}</b></div><div class="strip"><i :style="{width:r[3+i]/r[3]*85+'%',background:i>=3?'var(--amber)':'var(--ac)'}"/></div></div>
  <div class="answer" aria-live="polite">{{r[2]}} 个线程块。显存读取约为有效 KV 的 {{(100*r[6]/r[3]).toFixed(1)}}%。</div>
 </div>
 <figcaption>普通调用的八次范围均值。每个长度按有效 KV 重新定标。显存计数还会包括其他访问，比例不能直接换算成缓存命中率。</figcaption>
</figure>
</template>
