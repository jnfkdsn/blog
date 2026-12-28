<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const mode=ref(1)
const shared=computed(()=>mode.value===1)
const order=computed(()=>mode.value?['A','临时','C']:['A','C'])
const draws=computed(()=>[.15,...(shared.value?[.85,.25]:mode.value?[null,.85]:[.85])])
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">固定 0.15、0.85、0.25 三个均匀数</div><div class="controls"><button type="button" v-for="(label,i) in ['原批次','填充也抽样','先筛选再抽样']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{ label }}</button></div>
    <div v-for="(n,i) in order" class="meter" :key="n"><div class="readout"><b>{{n}}</b><span>{{draws[i]===null?'跳过':'u = '+draws[i]}}</span><span>{{n==='临时'?'不发布':'输出 '+Number(draws[i]>=.6)}}</span></div>
    <div class="lane"><i style="left:60%;width:1px"></i><i v-if="draws[i]!==null" :style="{left:draws[i]*100+'%',width:'6px'}"></i></div></div>
    <div aria-live="polite" class="result">C 取第 {{shared?3:2}} 个随机数，输出 {{shared?0:1}}。下一项从第 {{shared?4:3}} 个开始。</div>
  </div>
  <figcaption>右侧细线标记分界点 0.6。这里的筛选保留了 A、C 原有的相对顺序，交换二者后仍需单独考虑随机数归属。</figcaption>
</figure>
</template>
