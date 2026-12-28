<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
const unsafe=ref(false), step=ref(3)
const ops=computed(()=>unsafe.value?['A 写 5','B 写 7','A 读取','B 读取']:['A 写 5','A 读取','B 写 7','B 读取'])
const state=computed(()=>{
 let t='—',a='—',b='—'
 for(const op of ops.value.slice(0,step.value)){
   if(op.endsWith('5'))t=5
   else if(op.endsWith('7'))t=7
   else if(op[0]==='A')a=2*t
   else b=2*t
 }
 return {t,a,b}
})
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">一个临时块 T，输入恒为 4</div>
    <div class="controls"><button :aria-pressed="!unsafe" @click="unsafe=false">顺序重放</button><button :aria-pressed="unsafe" @click="unsafe=true">让 B 提前写</button></div>
    <div class="stepbar"><span v-for="(v,i) in ops" :key="v" :class="{yes:i&lt;step}">{{v}}</span></div>
    <input type="range" min="0" max="4" v-model.number="step" aria-label="已执行的读写次数"/>
    <div aria-live="polite">
      <div class="readout"><strong>第 {{step}} 步</strong><span>T = {{state.t}}</span><span>A = {{state.a}}</span><span>B = {{state.b}}</span></div>
      <div class="result">{{state.a===14?'A 读到 B 的临时值，输出应为 10。':unsafe&&step===2?'A 的临时结果已被覆盖。':state.a===10?'A 已读完临时值。':'A 还未读取临时值。'}}</div>
    </div>
  </div>
  <figcaption>第一条路径与实测程序的顺序相同。第二条是用读写次序构造的反例，没有在设备上触发竞态。</figcaption>
</figure>
</template>
