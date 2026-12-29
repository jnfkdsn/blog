<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const full=[3,6,9,18,24], part=[1,2,4,8,16,24]
const cases=[['四条等长',4,12,true],['同为十二行',2,12,false],['五行混合',2,5,false],['九行整图',3,9,true],['五条等长',5,15,true]]
const id=ref(0), c=computed(()=>cases[id.value])
const next=t=>t.find(n=>n>=c.value[2])
const result=computed(()=>{
 const [,r,n,ok]=c.value, f=next(full), p=next(part)
 const old=f<=p && ok ? '整图 '+f : p<=f?'分段图 '+p:'无图 '+n
 return {f,p,r,n,old,now:ok?'整图 '+f:'分段图 '+p}
})
</script>

<template>
<figure class="ve vc gen rgx" data-demo="LadderSearch">
<div class="controls"><button v-for="([s],i) in cases" :key="s" @click="id=i" :aria-pressed="i===id">{{s}}</button></div>
<div class="tape"><strong>输入</strong>{{result.r}} 条 · {{result.n}} 行 · {{c[3]?'每条 3 行':'没有等长保证'}}</div>
<div class="tape" v-for="[s,items] in [['整图',full],['分段图',part]]" :key="s"><strong>{{s}}</strong><span v-for="n in items" :key="n" :class="{sel:n===next(items)}">{{n}}</span></div>
<div class="trace"><b>合并查找</b><span class="slot cut">{{result.old}}</span></div>
<div class="trace"><b>分别查找</b><span class="slot ok">{{result.now}}</span></div>
<div class="readout" aria-live="polite">{{c[3]?'整图能容纳 '+result.f/3+' 条等长请求。':'即使行数装得下，等长整图也不适用。'}}{{result.old===result.now?'两种算法的最终选择相同。':'合并查找只检查 '+Math.min(result.f,result.p)+' 行这一档。'}}</div>
<figcaption>蓝框标出各自第一个装得下的行数。选择混合批次，可以看到容量与兼容性各自排除了什么。</figcaption>
</figure>
</template>
