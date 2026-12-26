<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const len=ref(2177),parts=ref(5)
const rows=computed(()=>Array.from({length:parts.value},(_,i)=>{
 const edge=n=>Math.min(len.value,64*Math.floor(n*Math.ceil(len.value/64)/parts.value))
 return [edge(i),edge(i+1)]
}))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">给每一段分配完整的键块<span class="label">每块 64 个键</span></div>
<div class="options"><button v-for="n in [129,1473,2177]" :aria-pressed="len===n" @click="len=n">{{n}} 个键</button></div>
<label class="line">{{parts}} 段<input type="range" min="1" max="12" v-model.number="parts"></label>
<div v-for="([a,b],i) in rows" class="range"><b>{{i}}</b><div class="strip"><i :style="{left:100*a/len+'%',width:100*(b-a)/len+'%'}"></i></div><span>{{a===b?'空段':a+'–'+(b-1)}}</span></div>
<div class="answer" aria-live="polite">{{Math.ceil(len/64)}} 个键块，{{rows.filter(([a,b])=>a===b).length}} 个空段。按七条请求、每条 15 头、值宽 64，{{parts===1?'直接写回。':'局部工作区为 '+(27300*parts)+' 字节。'}}</div>
</div><figcaption>每条横线都代表一条完整历史，彩色部分是这一段负责的键。段号和键号从 0 开始，右侧写出首尾有效键。</figcaption></figure>
</template>
<style scoped>.range{display:grid;grid-template-columns:20px 1fr 82px;gap:8px;align-items:center;text-align:right;margin:5px 0;font-size:13px}.range b{text-align:left}.range .strip i{position:absolute;top:0}</style>
