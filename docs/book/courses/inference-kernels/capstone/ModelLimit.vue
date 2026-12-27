<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const data=[[3073,"auto",48,12.6484375,13.207775115966797,0.024585723876953125,1.9855194091796875,0.6066741943359375,92.648],[3073,"six",184,12.6484375,13.55242919921875,0.08007431030273438,2.157012939453125,0.3652496337890625,30.1213],[6145,"auto",48,24.6484375,25.83318328857422,0.0246124267578125,3.808563232421875,1.161712646484375,182.4427],[6145,"six",184,24.6484375,26.061077117919922,0.08019256591796875,7.91827392578125,2.5312347412109375,42.0887],[12289,"auto",48,48.6484375,50.950340270996094,0.348175048828125,50.03886413574219,4.2723541259765625,387.5687],[12289,"six",184,48.6484375,50.33112335205078,0.084228515625,49.91302490234375,3.5292510986328125,362.1807]]
const n=ref(5),a=ref(1)
const r=computed(()=>data[n.value])
const times=computed(()=>{let p=r.value;return [(p[6]+p[7])*2006.006/(256*a.value),(p[4]+p[5])*8.43/8,p[3]*2**21*1034.88/(2*2048**3)]})
const pred=computed(()=>Math.max(...times.value))
</script>
<template>
<figure class="ker cs-modellimit">
 <div class="panel">
  <div class="top">只改变显存服务速率<span class="label">时间单位为微秒</span></div>
  <div class="options"><button v-for="(t,i) in data" :aria-pressed="n===i" @click="n=i">{{t[0]}} · {{t[1]==='auto'?'默认':'六段'}}</button></div>
<div class="line"><span>带宽 × {{a.toFixed(1)}}</span><input type="range" min="0.5" max="10" step="0.1" v-model.number="a" aria-label="显存带宽倍数"></div>
<div v-for="(s,i) in ['显存读写','L2 读写','有用乘加']" :key="s"><div class="line"><span>{{s}}</span><b>{{times[i].toFixed(2)}}</b></div><div class="strip"><i :style="{width:100*times[i]/Math.max(pred,r[8])+'%'}"/></div></div>
<div class="metrics"><span>模型估计<b>{{pred.toFixed(2)}}</b></span><span>原设备计时<b>{{r[8].toFixed(2)}}</b></span></div>
  <div class="answer" aria-live="polite">当前估计主要取决于{{['显存服务','L2 服务','乘加吞吐'][times.indexOf(pred)]}}。带宽约为原来的 {{(a*times[0]/Math.max(times[1],times[2])).toFixed(2)}} 倍时，主导项切换。</div>
 </div>
 <figcaption>刻意保留首次估计的测量条件。流量取普通调用，时间取图重放，滑块不会改变原设备的计时。6145 的反证见下文。</figcaption>
</figure>
</template>
