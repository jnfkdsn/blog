<script setup>
import {ref, computed} from 'vue'
import data from './samples.js'
import '../circuits/circuit.css'
const back=ref(true),alloc=ref(true)
const records=computed(()=>data.policies.find(x=>x.allocate===alloc.value&&x.write===(back.value?'back':'through')))
const count=type=>records.value.traffic.filter(t=>t.kind===type).reduce((s,t)=>s+t.size,0)
const action={fill:'取入',write:'下写',writeback:'写回'}
</script>
<template>
<figure class="ckt policies">
  <div class="bar"><button v-for="v in [true,false]" :key="'b'+v" :aria-pressed="back===v" @click="back=v">{{v?'写回':'写直达'}}</button></div>
  <div class="bar"><button v-for="v in [true,false]" :key="'a'+v" :aria-pressed="alloc===v" @click="alloc=v">{{v?'写分配':'写缺失绕过'}}</button></div>
  <div class="flow" v-for="(op,i) in ['写 A','写 A+4','读 B','读 A']" :key="op">
    <b>{{op}}</b><div><span v-for="x in records.traffic.filter(x=>x.tx===i)" :key="x.kind" :class="{out:x.kind!=='fill'}" :style="{flexBasis:2.5*x.size+'%'}">{{action[x.kind]}} {{x.address===8256?'B':x.address===8196?'A+4':'A'}} · {{x.size}} B</span><small v-if="!records.traffic.some(x=>x.tx===i)">本级修改，无下层传输</small></div>
  </div>
  <div class="answer" aria-live="polite">取入 {{count('fill')}} B，送出 {{count('write')+count('writeback')}} B。两次读取依次得到 {{records.reads.join('、')}}。</div>
</figure>
</template>
<style scoped>
.flow{display:grid;grid-template-columns:4.5em 1fr;align-items:center;padding:6px 0;border-top:1px solid var(--wire)}
.flow>div{display:flex;gap:4px;flex-wrap:wrap}
.flow span{min-width:max-content;text-align:center;font-size:13px;padding:4px 6px;border-radius:4px;background:var(--tint);color:var(--sel)}
.flow .out{border:1px dashed var(--mute);background:var(--vp-c-bg);color:var(--ink)}
</style>
