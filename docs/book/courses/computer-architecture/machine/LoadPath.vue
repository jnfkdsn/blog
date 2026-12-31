<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const second=ref(false)
const phase=ref(3)
const a=computed(()=>second.value?'2004':'2000')
const y=computed(()=>second.value?5:3)
const blocks=computed(()=>[
 [95,5,'PC · 1008',0], [95,59,'指令口 · LW',1], [12,119,'x10 → '+a.value,2],[176,119,'偏移 0',2],
 [95,178,'加法 · '+a.value,3],[95,235,'数据口 → '+y.value,4],[95,295,'x6 ← '+y.value,5],
 [224,59,'加四',1],[224,295,'PC ← 100c',5]
])
const paths=[
 ['M150 37V59',1],['M150 91V103H67V119',2],['M150 103H231V119',2],
 ['M67 151V163H120V178',3],['M231 151V163H180V178',3],
 ['M150 210V235',4],['M150 267V295',5],['M205 21H279V59',1],['M302 91V295',1],
 ['M95 74H5V311H95',1]
]
</script>
<template>
<figure class="ckt">
 <div class="bar"><button v-for="k in [0,1]" :key="k" :aria-pressed="+second===k" @click="second=!!k">第 {{k+1}} 次 LW</button><label>追踪<input type="range" min="0" max="5" v-model.number="phase"></label></div>
 <svg style="display:block;max-width:540px;margin:auto" viewBox="0 0 342 334" role="img" aria-label="PC 分别接向取指和加四。寄存器读数和偏移相加再读内存，目的编号从指令旁路直达写口。">
  <defs><marker id="lw-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8" fill="var(--mute)"/></marker></defs>
  <path v-for="([d,p],i) in paths" :key="i" :d="d" :class="phase>=p?'on':'line'" marker-end="url(#lw-arrow)" :opacity="phase>=p?1:.35"/>
  <g text-anchor="middle">
   <g v-for="([x,b,t,p],j) in blocks" :key="j" :opacity="phase>=p?1:.68">
    <rect :x="x" :y="b" width="110" height="32" rx="6" :stroke="phase>=p?'var(--sel)':'var(--wire)'" :fill="phase===p?'var(--tint)':'var(--vp-c-bg)'"/>
    <text :x="x+55" :y="b+21">{{t}}</text>
   </g>
   <text x="46" y="202">rd = 6</text><text x="269" y="225">100c</text>
   <text x="43" y="280">写编号</text>
  </g>
 </svg>
 <div class="answer" aria-live="polite">{{['旧 PC 和寄存器值已经确定。','取指给出源和目的编号。右路可以独立计算顺序 PC。','基址和偏移从不同部件送来，右路保持顺序地址。','基址加偏移，得到本轮的数据地址。','数据就绪，x6 的旧值仍为 '+(second?3:0)+'。','同一个沿更新 x6 和 PC。'][phase]}}</div>
 <div class="small">滑块只分解依赖关系。整幅图只有最后一次更新需要新的时钟沿。省略写使能检查。</div>
</figure>
</template>
