<script setup>
import { computed, ref } from 'vue'
import rows from '../../../../../examples/computer-architecture/processor/results/loop.json'
import image from '../../../../../examples/computer-architecture/processor/images/sum.json'
import '../circuits/circuit.css'
const hex = (n,w=4) => n.toString(16).padStart(w,'0')
const choice=ref(0)
// Recover the two source values *before* the selected instruction, even for rd=rs1.
function sum(seq,label,op,asm) {
  const reg=Array(32).fill(0)
  reg.splice(10,image.args.length,...image.args)
  for (const {event:e} of rows) {
    if (!e) continue
    if (e.seq===seq)
      return {label,op,asm,pc:e.pc,word:e.word,a:reg[e.word>>15&31],b:reg[e.word>>20&31],read:e.access?.value}
    if (e.rd) reg[e.rd[0]]=e.rd[1]
  }
}
const cases=[
  sum(6,'BNE 跳转','BNE','bne a1, zero, again'),
  sum(11,'BNE 顺序','BNE','bne a1, zero, again'),
  sum(3,'ADD','ADD','add t0, t0, t1'),
  sum(2,'LW','LW','lw t1, 0(a0)'),
  sum(12,'SW','SW','sw t0, 0(a2)'),
  ...[0x1009,0x100b].map(a=>({label:'JALR · '+hex(a),op:'JALR',asm:'jalr a0, 0(a0)',pc:0x1000,word:0x00050567,a}))
]
const v=computed(()=>{
  const c=cases[choice.value], {op,word:w,a,b,pc}=c
  const br=op==='BNE', j=op==='JALR', add=op==='ADD', lw=op==='LW', sw=op==='SW'
  const mem=lw||sw, wr=add||lw||j, useB=add||br
  const i=br ? (w>>31<<12 | (w>>7&1)<<11 | (w>>25&63)<<5 | (w>>8&15)<<1)
             : sw ? (w>>25<<5 | w>>7&31) : w>>20
  const l=pc+4, p=pc+i, u=useB?b:i
  const y=(br?a-u:a+u)>>>0
  const take=br&&y!==0, n=j?(y&~1):take?p:l
  // All the data addresses in this selection are accepted by the platform.
  const ok=n%4===0
  const wb=j?l:lw?c.read:y, rd=w>>7&31
  return {...c,br,j,add,lw,sw,mem,wr,useB,i,l,p,u,y,take,n,ok,wb,rd}
})
const cells=computed(()=>{
  const {pc,word,op,a,b,useB,sw,add,br,j,lw,mem,wr,i,l,p,y,take,n,ok,wb,rd}=v.value
  return [
    [24,9,70,'PC',hex(pc),true],
    [122,9,116,'指令存储器',hex(word,8),true],
    [267,9,111,'译码控制 C',op,true],
    [27,107,81,'PC + 4','L '+hex(l),true],
    [130,107,84,'立即数 I',add?'—':String(i),!add],
    [235,107,143,'寄存器堆 · 双读',hex(a)+' / '+(useB||sw?hex(b):'—'),true],
    [47,205,96,'PC + I',br?'P '+hex(p):'P —',br],
    [173,205,99,'U 选择',useB?'B':'I',true],
    [105,278,87,'分支判定',br?'Z = '+ +(y===0):'—',br],
    [228,278,145,'ALU · A '+(br?'−':'+')+' U','Y '+hex(y),true],
    [44,374,159,'下一 PC 选择',(j?'Y 清位 0':take?'P':'L')+' → '+hex(n),true],
    [249,362,124,'数据地址检查',mem?'字对齐 · 合法':'—',mem],
    [249,437,124,'数据存储器',sw?'写 '+hex(b):lw?'读 '+hex(wb):'—',mem],
    [34,455,165,'对齐与写许可',ok?'通过':'目标未对齐',true],
    [240,525,133,'写回选择',wr?(lw?'读数':j?'L':'Y')+' → '+hex(wb):'—',wr]
  ]
})
const edges=computed(()=>{
  const {br,j,take,mem,sw,lw,add,wr,useB,ok}=v.value
  return [
    ['M94 34H122',true],['M238 34H267',true],
    ['M106 34V77H15V132H27',true],['M15 132V230H47',br],
    ['M170 59V81',true,false,true],['M170 81V107',!add],['M170 81H296V107',true],
    ['M153 157V184H104V205',br],
    ['M191 157V205',!useB],['M248 157V181',useB||sw,false,true],['M248 181V205',useB],
    ['M343 157V278',true],['M243 255V278',true],
    ['M248 181H385V462H373',sw],
    ['M228 303H192',br],['M147 328V374',br,true],
    ['M80 255V374',take],['M44 157V181H25V399H44',!j&&!take],
    ['M263 328V342H222',j||add,false,true],['M222 342H183V374',j],['M305 328V362',mem],
    ['M330 412V437',mem],['M311 487V525',lw],
    ['M222 342V550H240',add],
    ['M334 575V590H397V132H378',wr&&ok],
    ['M107 424V455',true],['M249 477H199',mem,true],['M267 510V525',j],
    ['M44 410H4V34H24',ok],['M119 505V545',true,true]
  ]
})
</script>
<template>
<figure class="ckt single-core">
  <div class="bar"><button v-for="(c,k) in cases" :key="k" :aria-pressed="choice===k" @click="choice=k">{{c.label}}</button></div>
  <div class="top mono">{{hex(v.pc)}} · {{v.asm}}<span class="small">字和地址用十六进制</span></div>
  <div class="signals">控制 C　U 选 {{v.useB?'B':'I'}} · {{v.br?'减，按 Z 选址':'加'}} · {{v.mem?(v.sw?'写内存':'读内存'):'不访存'}} · {{v.wr?'写回选 '+(v.j?'L':v.lw?'读数':'Y'):'禁写寄存器'}}</div>
  <svg viewBox="0 0 404 600" role="img" aria-label="单周期整机。左侧回线写 PC，右侧回线写寄存器。沿实线追踪数据，虚线传递判断结果，三个写使能见图下方。">
    <defs>
      <marker v-for="m in ['used','spare']" :id="'sc-'+m" :key="m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto"><path :fill="m==='used'?'var(--sel)':'var(--mute)'" d="M0 0L8 4 0 8Z"/></marker>
    </defs>
    <g v-for="active in [false,true]" :key="String(active)">
      <path v-for="[d,live,ctl,junction] in edges.filter(e=>e[1]===active)" :key="d" :d="d" :class="live?'used':'spare'" :stroke-dasharray="ctl?'5 3':null" :marker-end="junction?null:live?'url(#sc-used)':'url(#sc-spare)'"/>
    </g>
    <g fill="var(--sel)">
      <circle cx="106" cy="34" r="3.4"/><circle cx="170" cy="81" r="3.4"/>
      <circle cx="15" cy="132" r="3.4"/>
      <circle cx="248" cy="181" r="3.4" :fill="v.sw||v.useB?'var(--sel)':'var(--mute)'"/>
      <circle cx="222" cy="342" r="3.4" :fill="v.j||v.add?'var(--sel)':'var(--mute)'"/>
    </g>
    <g text-anchor="middle">
      <g v-for="([x,y,w,title,value,live],k) in cells" :key="k" :transform="'translate('+x+' '+y+')'" :class="{lit:live,bad:k===13&&!v.ok}">
        <rect :width="w" height="50" rx="7"/>
        <text :x="w/2" y="20">{{title}}</text><text class="val" :x="w/2" y="41">{{value}}</text>
      </g>
      <text x="236" y="76">源与目的编号</text>
      <text x="262" y="178">B</text><text x="328" y="230">A</text>
      <text x="209" y="296">Y</text>
      <text x="61" y="319">P</text><text x="42" y="280">L</text>
      <text x="115" y="565" class="cap">三个写使能</text>
      <text x="267" y="504">L</text>
      <text x="365" y="99" class="tag">写口</text>
      <text x="368" y="441" class="tag">B</text>
    </g>
  </svg>
  <div class="grid gates" aria-live="polite">
    <div :class="{hot:v.ok}">写 PC · {{+v.ok}}<b>{{v.ok?hex(v.n):'保持'}}</b></div>
    <div :class="{hot:v.ok&&v.wr}">写寄存器 · {{+(v.ok&&v.wr)}}<b>{{v.ok&&v.wr?'x'+v.rd+' ← '+hex(v.wb):'关闭'}}</b></div>
    <div :class="{hot:v.ok&&v.sw}">写内存 · {{+(v.ok&&v.sw)}}<b>{{v.ok&&v.sw?hex(v.y)+' ← '+hex(v.b):'关闭'}}</b></div>
  </div>
  <figcaption class="answer">{{v.br?'L、P 和减法结果都算出来了。'+(v.take?'差非零，取 P。':'差为零，取 L。'):v.sw?'把 B 送往内存，A 与偏移相加。寄存器写口关着。':v.lw?'Y 给出地址，写回的字来自数据存储器。':v.j?(v.ok?'先用旧 a0 求目标，同时准备把 L 写入 a0。':'L 和目标都已算出。清掉位 0 后，位 1 仍为 1，两个写口都不能开。'):'B 参加相加。Y 直接回到寄存器堆。'}}</figcaption>
</figure>
</template>
<style scoped>
.signals{margin:0 0 8px;padding:6px 8px;border-radius:5px;background:var(--vp-c-bg);font-size:13px}
.single-core svg{display:block;max-width:490px;margin:auto}
.single-core svg text{font-size:16px}
.single-core .val{font-weight:600}
.single-core rect{fill:var(--vp-c-bg);stroke:var(--wire)}
.lit rect{fill:var(--tint);stroke:var(--sel)}
.lit .val,.single-core .cap{fill:var(--sel)}
.bad rect{fill:var(--vp-c-warning-soft);stroke:var(--vp-c-warning-1)}
.bad .val{fill:var(--vp-c-warning-1)}
.used,.spare{stroke:var(--sel);stroke-width:2.5;fill:none}
.spare{stroke:var(--mute);stroke-width:1.6;opacity:.53}
.single-core .tag{paint-order:stroke;stroke:var(--vp-c-bg-soft);stroke-width:5}
.gates{grid-template-columns:.8fr 1.1fr 1.1fr;font-size:clamp(12px,2.7vw,14px)}
.gates div{border:1px solid var(--wire);border-radius:6px;padding:6px 0}
.gates b{display:block;overflow-wrap:anywhere}
</style>
