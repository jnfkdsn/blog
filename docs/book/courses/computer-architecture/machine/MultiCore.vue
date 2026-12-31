<script setup>
import { computed, ref } from 'vue'
import rows from '../../../../../examples/computer-architecture/processor/results/loop.json'
import '../circuits/circuit.css'

const hex=n=>n.toString(16).padStart(4,'0')
const pick=seq=>rows.filter(r=>r.seq===seq)
// For the last SW, change only the reply and remove W (results/failed.txt).
const failed=pick(12).slice(0,-1).map(r=>r.pins?.reply?{...r,pins:{...r.pins,error:true}}:r)
const samples=[
  {title:'LW',run:pick(2),a:0x2000,i:0,rd:'x6',op:'LW'},
  {title:'ADD',run:pick(3),a:0,b:3,rd:'x5',op:'ADD'},
  {title:'SW',run:pick(12),a:0x2300,b:8,i:0,op:'SW'},
  {title:'SW 失败',run:failed,a:0x2300,b:8,i:0,op:'SW'},
  {title:'BNE 跳转',run:pick(6),a:1,b:0,i:-16,op:'BNE'},
  {title:'BNE 顺序',run:pick(11),a:0,b:0,i:-16,op:'BNE'},
  // The four phases for nested are printed in results/call.txt.
  {title:'JAL',run:[...'FDXW'].map((phase,k)=>({phase,cycle:15+k,pc:0x100c})),i:24,rd:'x1',op:'JAL'},
  {title:'结束',run:pick(15),op:'停'}
]
const index=ref(0), step=ref(1)
const s=computed(()=>samples[index.value])
function choose(k) {
  index.value=k
  step.value=s.value.run===failed?failed.length-1:Math.min(2,s.value.run.length-1)
}
const v=computed(()=>{
  const {op,a,b,i,run,rd}=s.value
  const {cycle,pc,phase,pins:p}=run[step.value]
  const end=op==='停', jal=op==='JAL', br=op==='BNE', lw=op==='LW', sw=op==='SW'
  const f=phase==='F'&&!end, d=phase==='D', x=phase==='X', m=phase==='M', w=phase==='W'
  const link=pc+4, relative=br||jal, jump=jal||(br&&a!==b)
  const add=op==='ADD', y=add?a+b:(relative?pc:a)+i
  const nextPC=jump?y:link
  const next=end?'结束':p?.error?'故障':run[step.value+1]?.phase??'F'
  const loadReply=!!(lw&&p?.reply&&!p.error)
  const read=loadReply?p.read:w&&lw?run[step.value-1].pins.read:null
  const update=w?['PC',...(sw?['内存']:rd?[rd]:[])].join('、'):'无'
  const latch= f?'IR 取入 '+op :
    d?(jal?'':'A、B 锁存读口，')+'next_pc ← '+hex(link) :
    x&&jal?'value ← 旧 next_pc，next_pc ← '+hex(y) :
    x&&br?(jump?'比较不等，next_pc ← '+hex(y):'比较相等，保留 next_pc') :
    x&&add?'value ← '+hex(y) :
    x?'address ← '+hex(y)+'，sent ← 0' :
    m?(p.error?'失败回应，停在本条指令':p.reply?(sw?'取得写许可，转 W':'value ← '+hex(read)+'，转 W'):p.grant?'接受请求，sent ← 1':'请求未被接受，保持原值') :
    w?'PC ← '+hex(nextPC)+(sw?'，内存写入 '+hex(b):rd?'，'+rd+' ← '+hex(jal?link:add?y:read):'') :
    'PC 已到结束地址，不取指'
  return {op,a,b,i,add,cycle,pc,phase,p,link,jump,y,relative,rd,nextPC,next,loadReply,read,update,latch,f,d,x,m,w,end,jal,br,lw,sw}
})
const stateEdges=[
  ['FD','M70 54H117'],['DX','M173 54H216'],['XW','M272 54H328'],
  ['WF','M356 34V11H42V34'],['XM','M244 74V113'],
  ['MM','M272 140H290V173H259V154'],['MW','M272 124H356V74'],
  ['F结束','M29 74V113'],['F故障','M57 74V94H102V184'],
  ['D故障','M145 74V184'],['X故障','M226 74V100H193V184'],
  ['M故障','M231 154V184']
]
const boxes=computed(()=>{
  const {op,a,b,i,add,pc,link,jump,y,nextPC,loadReply,read,relative,p,f,d,x,m,w,end,jal,br,lw,sw,rd}=v.value
  const src=jal||end?'—':hex(a)+' / '+(b===undefined?'—':hex(b))
  const taken=x&&jump
  return [
    [26,8,70,'PC',hex(pc),w||f||d||(x&&relative)],
    [119,8,88,'指令口',f?op:'—',f],
    [237,8,58,'IR',end?'—':op,f],
    [313,8,74,'译码',f||end?'—':op,d||x],
    [51,85,122,'寄存器堆',d?src:w&&rd?'写 '+rd:'—',(d&&!jal)||(w&&!!rd)],
    [211,85,130,'A / B',f||end?'—':src,d&&!jal],
    [43,165,147,'ALU 输入选择',d?'PC，4':x?(relative?'PC，I':add?'A，B':'A，I'):'—',d||x],
    [219,165,136,'独立比较 A ≠ B',x&&br?(jump?'真，换目标':'假，保持'):'—',x&&br],
    [43,243,147,'共享 ALU',d?hex(pc)+' + 4':x?hex(relative?pc:a)+(i<0?' − ':' + ')+(add?b:Math.abs(i)):'—',d||x],
    [237,243,129,'address',(sw||lw)&&(x||m||w)?hex(y):'—',x&&(lw||sw)],
    [231,320,144,'数据端口',m?(p.error?'回应失败':p.reply?'回应成功':p.grant?'接受':'等待接受'):w&&sw?'写 '+hex(b):'—',m||(w&&sw)],
    [42,397,143,'next_pc',f||end?'—':hex(d?link:nextPC),d||taken],
    [230,397,145,'value',(jal||add)&&(x||w)?hex(jal?link:y):read!=null?hex(read):'—',!!(x&&(jal||add)||loadReply)]
  ]
})
const wires=computed(()=>{
  const {f,d,x,m,w,add,jal,br,relative,sw,lw,jump,rd,loadReply}=v.value
  return [
    ['M96 32H119',f],['M207 32H237',f],['M295 32H313',d||x],
    ['M255 56V69H115V85',(d&&!jal)||(w&&!!rd)],
    ['M173 109H211',d&&!jal],['M228 133V148H164V165',x&&(!relative)],
    ['M280 133V165',x&&br],['M26 32H17V189H43',d||x&&relative],['M86 151V165',d||x&&!add],
    ['M111 213V243',d||x],['M190 267H237',x&&(sw||lw)],
    ['M111 291V397',d||x&&jump],['M297 291V320',m||w&&sw],
    ['M341 109H386V344H375',sw&&(m||w)],['M302 368V397',loadReply],
    ['M185 421H230',x&&jal],['M42 421H4V32H26',w],
    ['M315 445V461H29V109H51',w&&!!rd],
    ['M190 281H207V404H230',x&&add],
    ['M219 189H201V349H111',x&&br,true]
  ]
})
</script>

<template>
<figure class="ckt multi-core">
  <div class="bar"><button v-for="(o,k) in samples" :key="k" :aria-pressed="index===k" @click="choose(k)">{{o.title}}</button></div>
  <div class="top">{{v.jal?'nested':'sum'}} · PC {{hex(v.pc)}}<span>第 {{v.cycle}} 拍　{{v.phase}} → {{v.next}}</span></div>
  <svg class="fsm" viewBox="0 0 400 220" role="img" aria-label="控制状态转移。X 可以跳过 M，M 可以等待，W 回到取指。取指可以结束，提交前的四个阶段都可能报告故障。">
    <defs>
      <marker v-for="m in ['used','spare']" :id="'fsm-'+m" :key="m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path :fill="m==='used'?'var(--sel)':'var(--mute)'" d="M0 0L8 4 0 8Z"/></marker>
    </defs>
    <path v-for="[k,d] in stateEdges" :key="k" :d="d" :class="k===v.phase+v.next?'used':'spare'" :stroke-dasharray="k.endsWith('故障')?'4 3':null" :marker-end="k===v.phase+v.next?'url(#fsm-used)':'url(#fsm-spare)'"/>
    <g text-anchor="middle">
      <g v-for="[k,x,y] in [['F',42,54],['D',145,54],['X',244,54],['M',244,134],['W',356,54]]" :key="k" :class="{lit:v.phase===k}">
        <rect :x="x-28" :y="y-20" width="56" height="40" rx="8"/><text :x="x" :y="y+6">{{k}}</text>
      </g>
      <g :class="{lit:v.end}"><rect x="1" y="113" width="89" height="40" rx="7"/><text x="45" y="139">正常结束</text></g>
      <g :class="{lit:v.next==='故障'}"><rect x="64" y="184" width="204" height="33" rx="7"/><text x="166" y="206">故障 · 试验台停止</text></g>
      <text x="164" y="26">取下一条</text><text x="301" y="45">其他</text>
      <text x="267" y="100">访存</text><text x="326" y="116">成功</text><text x="328" y="161">等待</text>
    </g>
  </svg>
  <div class="steps" :style="{gridTemplateColumns:'repeat('+s.run.length+', 1fr)'}">
    <button v-for="(r,j) in s.run" :key="j" :aria-pressed="j===step" @click="step=j"><b>{{r.phase}}</b><br>{{r.cycle}}</button>
  </div>
  <div class="answer" aria-live="polite">
    {{v.phase}} 拍末　{{v.latch}}<br>架构写入　{{v.update}}
    <div v-if="v.m" class="small mono">req {{+v.p.req}}　grant {{+v.p.grant}}　reply {{+v.p.reply}}</div>
  </div>
  <svg viewBox="0 0 400 469" role="img" aria-label="同一台多周期机中，一只 ALU 由 D 和 X 分时使用。左侧 next_pc 写回 PC，右侧 value 写回寄存器。两条回线只在 W 允许架构更新。">
    <defs>
      <marker v-for="m in ['used','spare']" :id="'mc-'+m" :key="m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path :fill="m==='used'?'var(--sel)':'var(--mute)'" d="M0 0L8 4 0 8Z"/></marker>
    </defs>
    <g v-for="active in [false,true]" :key="String(active)">
      <path v-for="[d,live,ctrl] in wires.filter(e=>e[1]===active)" :key="d" :d="d" :class="live?'used':'spare'" :stroke-dasharray="ctrl?'4 3':null" :marker-end="live?'url(#mc-used)':'url(#mc-spare)'"/>
    </g>
    <g text-anchor="middle">
      <g v-for="([x,y,w,title,value,live],k) in boxes" :key="k" :transform="'translate('+x+' '+y+')'" :class="{lit:live}">
        <rect :width="w" height="48" rx="6"/>
        <text :x="w/2" y="19">{{title}}</text><text :x="w/2" y="40" class="val">{{value}}</text>
      </g>
      <text x="85" y="148">4 / I</text><text x="362" y="101">B</text>
      <text x="73" y="310">Y</text><text x="71" y="332">{{v.d?hex(v.link):v.x?hex(v.y):''}}</text><text x="168" y="335">选目标</text>
      <text x="202" y="443">L</text>
    </g>
  </svg>
  <figcaption class="small">有色线是本拍使用的数据或判定。IR、A / B、address、next_pc、value 显示沿后要用的内容，新写入的有效值着色。横线表示无关值。PC 显示沿前地址。地址与数据用十六进制，来自 IR 的偏移用十进制。</figcaption>
</figure>
</template>

<style scoped>
.multi-core svg{display:block;max-width:460px;margin:10px auto}
.multi-core svg text{font-size:16px}
.multi-core rect{fill:var(--vp-c-bg);stroke:var(--mute)}
.multi-core .lit rect{stroke:var(--sel);fill:var(--tint);stroke-width:1.8}
.multi-core .lit .val,.multi-core .fsm .lit text{font-weight:650;fill:var(--sel)}
.used,.spare{stroke:var(--sel);stroke-width:2.8;fill:none}
.spare{stroke:var(--mute);stroke-width:1.7;opacity:.65}
.steps{display:grid;gap:4px}
.steps button{padding:3px 0}
</style>
