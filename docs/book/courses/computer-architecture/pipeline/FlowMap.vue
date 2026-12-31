<script setup>
import {ref,computed} from 'vue'
import {traces,hex,event,src,stages} from './trace.js'
import '../circuits/circuit.css'
const samples=[
  ['加载供数','sum',7,'W 把刚读出的 3 送到 X。沿前寄存器堆里的 x6 仍是旧值。'],
  ['两个来源','early',6,'X 的两个输入分属 M 和 W，必须各有一个选择器。'],
  ['循环回边','sum',10,'比较用的 x11 还在 M。下一拍 F 改取 1008，D 和 F 中的两项取消。'],
  ['写入内存','sum',21,'W 让存储生效，X 的返回指令同时改变取指地址。']
]
const k=ref(0)
const t=computed(()=>traces[samples[k.value][1]][samples[k.value][2]-1])
const units=['F · 指令口和加四','D · 译码与源编号','X · 选源、运算与判定','M · 数据端口','W · 提交']
const links=computed(()=>[
 ['M252 282H327V214H252','M → X',t.value.sources.some(s=>s.via==='M'),291,266],
 ['M252 371H379V197H252','W → X',t.value.sources.some(s=>s.via==='W'),316,358],
 ['M72 199H13V35H72','改取',t.value.action==='redirect',41,121],
 ['M72 374H29V296','写回',!!t.value.event?.rd,51,342],
 ['M29 258V221H72','读',t.value.sources.some(s=>s.via==='RF'),47,247]
])
</script>
<template>
<figure class="ckt flow-map">
  <div class="bar"><button v-for="(a,i) in samples" :key="i" @click="k=i" :aria-pressed="k===i">{{a[0]}}</button></div>
  <div class="top">{{samples[k][1]}} · 第 {{t.cycle}} 拍 <span class="small">横条是级间寄存器</span></div>
  <svg viewBox="0 0 390 418" role="img" aria-label="五级整机。相邻级通过寄存器传递指令和数据，M、W 的输出可送往 X。X 可改写取指方向，W 可写寄存器堆。">
    <defs><marker v-for="kind in ['a','p']" :key="kind" :id="'fm-'+kind" markerWidth="5" markerHeight="5" viewBox="0 0 8 8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4 0 8Z" :fill="kind==='a'?'var(--sel)':'var(--mute)'"/></marker></defs>
    <g text-anchor="middle">
      <g v-for="(label,i) in units" :key="i" :transform="'translate(72 '+(8+i*85)+')'">
        <rect width="180" height="55" rx="7" :class="{filled:t.slots[i]}" />
        <text x="90" y="22">{{label}}</text>
        <text x="90" y="43" class="value">{{t.slots[i]?t.slots[i]+' 号 · '+hex(t.pcs[i]):'空'}}</text>
        <template v-if="i<4">
          <path class="line" d="M90 55V85" marker-end="url(#fm-p)"/>
          <rect x="39" y="65" width="102" height="7" class="latch"/>
        </template>
      </g>
      <g v-for="[d,name,live,x,y] in links" :key="name">
        <path :class="live?'on':'line'" :d="d" :marker-end="live?'url(#fm-a)':'url(#fm-p)'"/>
        <text :class="{em:live}" :x="x" :y="y">{{name}}</text>
      </g>
      <rect x="2" y="258" width="54" height="38" rx="5" class="filled" />
      <text x="29" y="283">RF</text>
      <text x="315" y="90">RF 表示</text><text x="315" y="114">寄存器堆</text>
    </g>
  </svg>
  <figcaption class="answer" aria-live="polite">X　{{t.sources.map(src).join('，')}}<br>W　{{event(t)}}<br>{{samples[k][3]}}</figcaption>
  <div class="small">地址用十六进制，寄存器值用十进制。</div>
</figure>
</template>
<style scoped>
.flow-map svg{display:block;max-width:490px;margin:auto}
.flow-map svg text{font-size:16px}
.flow-map svg .em,.flow-map svg .value{fill:var(--sel);font-weight:650}
.flow-map rect{fill:var(--vp-c-bg);stroke:var(--wire)}
.flow-map .filled{fill:var(--tint);stroke:var(--sel)}
.flow-map .latch{fill:var(--mute)}
.flow-map .line{opacity:.55}
</style>
