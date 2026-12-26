<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const row=ref(false),tri=ref(false),done=ref(4)
const path=computed(()=>{
 let a=[]
 for(let i=0;i<3;i++)for(let j=0;j<4;j++)if(!tri.value||j<=i+1)a.push(i*4+j)
 return row.value?a:a.sort((a,b)=>a%4-b%4||a-b)
})
const used=computed(()=>path.value.slice(0,done.value))
const state=i=>{
 const n=used.value.filter(k=>Math.floor(k/4)===i).length
 return n===(tri.value?i+2:4)?'已写完':n?'部分和':'未开始'
}
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">分数矩阵的访问次序<span class="label">每格 64 × 64</span></div>
<div class="options"><button v-for="(t,i) of ['先固定一列 K、V','先固定一行 Q']" :aria-pressed="row===!!i" @click="row=!!i">{{t}}</button><button :aria-pressed="tri" @click="tri=!tri;done=Math.min(done,path.length)">右下因果</button></div>
<div v-for="i in 3" class="band"><b>Q{{i-1}}</b><span v-for="j in 4" :class="{ok:used.includes(4*i+j-5),diag:tri&&j==i+1}">{{path.includes(4*i+j-5)?path.indexOf(4*i+j-5)+1:'×'}}</span><small>{{state(i-1)}}</small></div>
<label class="line">完成 {{done}} / {{path.length}} 块<input v-model.number="done" type="range" min="0" :max="path.length"></label>
<div class="answer" aria-live="polite">有 {{[0,1,2].filter(i=>state(i)==='部分和').length}} 组查询已开始且还需下一列。{{row?'各行独立，也可以同时开始。':'同一列内复用相同的键值。'}}</div>
</div><figcaption>数字为串行访问的先后，底色标出已完成的工作。因果模式下，斜线格仍需逐项检查，叉号格可以整体跳过。</figcaption></figure>
</template>
<style scoped>
.band{display:grid;grid-template-columns:26px repeat(4,1fr) 42px;gap:4px;align-items:center;text-align:center;margin:4px 0}
.band span{padding:9px 0;background-color:var(--vp-c-bg-soft);border:1px solid var(--edge);border-radius:5px}
.band .ok{color:var(--ac);border-color:var(--ac);background-color:var(--tile)}
.diag{background-image:linear-gradient(45deg,transparent 48%,var(--amber) 50%,transparent 52%)}
</style>
