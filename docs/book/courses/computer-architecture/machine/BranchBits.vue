<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
const op=ref(0), src=ref(1)
const list=[['BNE −16',0xfe0598e3,0x1018,'a1'],['BEQ +2',0x50163,0x1000,'a0']]
const inst=computed(()=>list[op.value])
const bits=computed(()=>{
 const w=inst.value[1]
 return [[31,1],[7,1],[25,6],[8,4]].map(([l,n])=>((w>>>l)&((1<<n)-1)).toString(2).padStart(n,'0')).concat('0')
})
const disp=computed(()=>parseInt(bits.value.join(''),2)-(bits.value[0]==='1'?8192:0))
const dest=computed(()=>inst.value[2]+disp.value)
const take=computed(()=>op.value===0 ? src.value!==0 : src.value===0)
</script>
<template>
<figure class="ckt">
 <div class="bar"><button v-for="(o,j) in list" :key="o[0]" :aria-pressed="j===op" @click="op=j">{{o[0]}}</button><span class="mono">{{inst[1].toString(16).padStart(8,'0')}}</span></div>
 <div class="grid" style="grid-template-columns:3fr 3fr 6fr 5fr 3fr">
  <div v-for="(b,j) in bits" :key="j" class="tile" :class="{hot:j===1||j===4}"><span class="small">{{['31','7','30…25','11…8','补零'][j]}}</span>{{b}}</div>
 </div>
 <div class="small" style="margin:8px 0 12px">位移 {{disp}} 字节 · PC {{inst[2].toString(16)}} → 候选 {{dest.toString(16)}}</div>
 <div class="bar">与零比较 <button v-for="v in [0,1]" :key="v" :aria-pressed="src===v" @click="src=v">{{inst[3]}} = {{v}}</button></div>
 <div class="answer" aria-live="polite"><template v-if="!take">条件不成立，顺序到 {{(inst[2]+4).toString(16)}}。不检查未选中的目标。</template><template v-else-if="dest%4">条件成立，但目标未按四字节对齐。PC 仍为 {{inst[2].toString(16)}}。</template><template v-else>条件成立，采用目标 {{dest.toString(16)}}。</template></div>
</figure>
</template>
