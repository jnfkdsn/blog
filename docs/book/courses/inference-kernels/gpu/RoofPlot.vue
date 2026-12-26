<script setup>
import {computed,ref} from 'vue'
import './panels.css'
const mode=ref('原校准'), i=ref(255/1032)
const B=computed(()=>mode.value==='带宽减半'?180.15/2:180.15)
const P=computed(()=>mode.value==='算力减半'?8065.97/2:8065.97)
const knee=computed(()=>P.value/B.value)
const rate=computed(()=>Math.min(P.value,B.value*i.value))
const x=v=>50+(Math.log2(v)+3)*26
const y=v=>212-(Math.log2(v)-3)*17
const adjust=e=>i.value=2**Number(e.target.value)
</script>
<template>
 <figure class="ker roof"><div class="panel">
  <div class="top">两种速率对算术强度的约束 <span class="label">双对数坐标</span></div>
  <div class="options"><button v-for="s in ['原校准','带宽减半','算力减半']" :key="s" :aria-pressed="mode===s" @click="mode=s">{{s}}</button></div>
  <svg viewBox="0 0 360 253" role="img" aria-label="Roofline 参照线，双对数坐标中低强度斜线的高度由带宽决定，越过交点后受计算速率限制">
   <text x="50" y="15">计算速率（GFLOP/s）</text>
   <g v-for="v in [16,64,256,1024,4096,16384]" :key="v">
    <line :x1="x(.125)" :x2="x(256)" :y1="y(v)" :y2="y(v)" stroke="var(--edge)"/>
    <text x="44" :y="y(v)+4" text-anchor="end">{{v}}</text>
   </g>
   <g v-for="v in [.125,1,8,64,256]" :key="v">
    <line :x1="x(v)" :x2="x(v)" y1="25" y2="212" stroke="var(--edge)"/>
    <text :x="x(v)" y="227" text-anchor="middle">{{v}}</text>
   </g>
   <path :d="'M50 25V212H336'" fill="none" stroke="var(--hint)"/>
   <text x="194" y="249" text-anchor="middle">算术强度（FLOP/字节）</text>
   <path :d="'M50 '+y(B*.125)+'L'+x(knee)+' '+y(P)+'H336'" stroke="var(--ac)" stroke-width="2.7" fill="none"/>
   <path :d="'M50 '+y(rate)+'H'+x(i)+'V212'" stroke="var(--amber)" fill="none" stroke-dasharray="4 3"/>
   <circle :cx="x(i)" :cy="y(rate)" r="4.4" fill="var(--amber)" stroke="var(--vp-c-bg)"/>
  </svg>
  <label class="line">算术强度<input type="range" min="-3" max="8" step="0.001" :value="Math.log2(i)" @input="adjust"><b class="num">{{i.toFixed(3)}}</b></label>
  <div class="options"><button @click="i=255/1032">行归约</button><button @click="i=knee">当前交点</button><button @click="i=128">强度 128</button></div>
  <div class="answer" aria-live="polite">交点 {{knee.toFixed(2)}} FLOP/字节。此处带宽对应 {{(B*i).toFixed(1)}} GFLOP/s，计算侧为 {{P.toFixed(1)}} GFLOP/s，较小值为 {{rate.toFixed(1)}} GFLOP/s。</div>
 </div>
 <figcaption>圆点是给定强度在经验参照线上的位置。行归约的强度很低，试着把算力减半，再改成只让带宽减半。切到右侧高强度区域，观察同样的改动是否还影响圆点。</figcaption></figure>
</template>
<style scoped>
.roof svg{display:block;width:100%;max-width:520px;margin:12px auto}
.roof svg text{fill:var(--hint);font-size:12.5px}
</style>
