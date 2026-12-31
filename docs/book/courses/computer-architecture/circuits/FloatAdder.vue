<script setup>
import { computed, ref } from 'vue'
import './circuit.css'
const examples = [
  ['对阶', 0b0011100, 0b0001011],
  ['相消', 0b0011000, 0b1010111],
  ['舍入进位', 0b0011000, 0b0010111],
  ['相差五阶', 0b0001001, 0b0110000],
  ['加法进位', 0b0011100, 0b0011100],
  ['特殊值', 0b0111000, 0b1111000]
]
const i = ref(0)
const bits = (x, n) => x.toString(2).padStart(n, '0')
const code = x => [x>>6,bits((x>>3)&7,3),bits(x&7,3)].join(' ')
const fixed = x => bits(x>>8,2)+'.'+bits(x&255,8)
function unpack(x) {
  const e = (x>>3)&7
  return { exp:Math.max(1,e)-3, sig:((e?8:0)+(x&7))<<5, neg:x>>6 }
}
// These finite cases have a positive, normal operand of greatest magnitude.
// Keep all alignment bits. Even a carry normalization shifts out only a zero.
const labels = ['比较与交换','右移对阶','有效数加减','找首个 1，规格化','舍入与阶码修正']
const route = computed(()=>{
  const [,x,y] = examples[i.value]
  const input = code(x)+'   '+code(y)
  // The only special input in the selector is +infinity plus -infinity.
  if (x===0b0111000 && y===0b1111000)
    return {special:true, input, stages:labels.map(l=>[l,'—']), result:'NaN'}
  let a=unpack(x), b=unpack(y)
  if ((x&63)<(y&63)) [a,b]=[b,a]
  const d=a.exp-b.exp, small=b.sig>>d
  const sub = a.neg!==b.neg
  const sum = a.sig+(sub?-small:small)
  const shift = Math.min(8-Math.floor(Math.log2(sum)),a.exp+2)
  const norm = shift<0?sum>>1:sum<<shift
  const e = a.exp-shift
  const l = norm>>5&1, g = norm>>4&1, r=norm>>3&1, s=+(!!(norm&7))
  const inc = g&(l|r|s)
  const rounded = (norm>>5)+inc
  const out = (e+2)*8+rounded
  return {
    special:false, input,
    stages:[
      (a.exp===unpack(x).exp?'保持':'交换')+'，指数差 '+d,
      fixed(a.sig)+'  '+(sub?'−':'+')+'  '+fixed(small),
      fixed(sum)+' × 2^'+a.exp,
      (shift<0?'右移 1':shift?'左移 '+shift:'保持')+'，'+fixed(norm)+' × 2^'+e,
      'L='+l+'  GRS='+g+r+s+'  '+(inc?'+1':'不加')+(rounded===16?'，升阶':'')
    ].map((v,j)=>[labels[j],v]),
    result:code(out)
  }
})
</script>

<template>
<figure class="ckt fp-add">
  <div class="bar">
    <button v-for="([name],k) in examples" :key="k" :aria-pressed="i===k" @click="i=k">{{name}}</button>
  </div>
  <div class="path">
    <div class="stage" :class="{hot:route.special}"><b>拆字段，检查特殊值</b><span class="mono">{{route.input}}</span></div>
    <div class="bypass" :class="{selected:route.special}"><span>{{route.special?'正负无穷相加':'特殊值结果'}}</span></div>
    <div v-for="([label,text],j) in route.stages" :key="j" class="stage" :class="{idle:route.special}">
      <b>{{label}}</b>
      <span v-if="!route.special" class="mono">{{text}}</span><span v-else>—</span>
    </div>
    <div class="stage hot" aria-live="polite"><b>选择结果并编码</b><span class="mono">{{route.result}}</span></div>
  </div>
  <figcaption class="small">按 s、E、F 读输入和输出。中间的有效数多留了一个整数位和五个小数位。图中的各行表示组合逻辑的分工。</figcaption>
</figure>
</template>
<style scoped>
.path{position:relative;display:grid;gap:16px;max-width:475px;margin:14px auto;padding-right:44px}
.stage{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0 10px;position:relative;padding:6px 10px;border:1px solid var(--wire);border-radius:7px;background:var(--vp-c-bg)}
.stage:not(:last-child)::after{content:"↓";position:absolute;top:100%;left:50%;line-height:16px;color:var(--sel)}
.stage .mono{white-space:pre-wrap;letter-spacing:-.03em;font-size:13px}
.bypass{position:absolute;top:7%;bottom:7%;right:16px;width:28px;border:2px solid var(--mute);border-left:0;border-radius:0 7px 7px 0;color:var(--mute)}
.bypass::after{content:"◀";position:absolute;bottom:-12px;left:-1px}
.bypass span{position:absolute;left:100%;top:50%;transform:translate(-47%,-50%);writing-mode:vertical-rl;background:var(--vp-c-bg-soft);padding:8px 0}
.selected{color:var(--sel);border-color:var(--sel)}
.idle{color:var(--mute)}
.path:has(.selected) .stage:not(:last-child)::after{color:var(--wire)}
</style>
