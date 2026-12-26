<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const a=ref(1),row=ref(1)
const list=computed(()=>Array.from({length:4},(_,i)=>{
 const b=i>=a.value
 const last=(b?3073:1025)-(b?4:a.value)+i
 return {owner:b?'B':'A',last,pg:Math.floor(last/16)+(b?65:0)}
}))
const r=computed(()=>list.value[row.value])
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">四行查询的因果边界<span class="label">qo_indptr = [0, {{a}}, 4]</span></div>
<div class="options"><button v-for="n in [1,2,3]" :aria-pressed="a===n" @click="a=n">A {{n}} + B {{4-n}}</button></div>
<div class="options"><button v-for="(x,i) of list" @click="row=i" :aria-pressed="row===i">{{i}} · {{x.owner}}{{x.last}}</button></div>
<div class="note">查询 {{row}} 所在请求的最后三个键</div>
<div class="tail"><span v-for="j in 3" :class="{yes:(r.owner==='A'?1021:3069)+j<=r.last}">{{(r.owner==='A'?1021:3069)+j}}<br>{{(r.owner==='A'?1021:3069)+j<=r.last?'可见':'未来'}}</span></div>
<div class="answer" aria-live="polite">行 {{row}} 属于 {{r.owner}}，末个可见键查页表第 {{r.pg}} 项、槽 {{r.last%16}}。四行每头共有 {{list.reduce((n,t)=>n+t.last+1,0)}} 对。</div>
</div><figcaption>下标从 0 开始。点选不同分组，观察同一个扁平行号的请求身份和末个可见键。每条请求的历史总长不变。</figcaption></figure>
</template>
<style scoped>.tail{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;text-align:center}.tail span{padding:8px 0;border-radius:5px;background:var(--vp-c-bg-soft);color:var(--hint)}.tail .yes{background:var(--tile);color:var(--ac)}</style>
