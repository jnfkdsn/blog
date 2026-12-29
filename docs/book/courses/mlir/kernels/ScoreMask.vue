<script setup>
import {computed,ref} from 'vue'
const limit=ref(5), skip=ref(true), s=[0,0,9,5,Math.log(2)]
const v=[[2,0],[0,4],[9,9],[5,5],[4,-1]]
const active=j=>j<limit.value&&(!skip.value||j<2||j===4)
const p=computed(()=>{
 const a=s.map((x,j)=>active(j)?Math.exp(x):0)
 const total=a.reduce((a,b)=>a+b,0)
 return a.map(x=>total?x/total:0)
})
const o=computed(()=>[0,1].map(t=>p.value.reduce((acc,x,j)=>acc+x*v[j][t],0)))
const f=x=>+x.toFixed(5)
</script>

<template>
  <section class="bench device-plot domain study" aria-label="切换查询可见范围，比较三行概率与输出">
    <div class="cap"><b>前缀边界与键掩码</b><small>编号从 0 开始</small></div>
    <div class="bar"><button v-for="n in [0,2,5]" :key="n" :aria-pressed="limit===n" @click="limit=n">边界 {{n}}</button></div>
    <label><input type="checkbox" v-model="skip">遮住键 2、3</label>
    <div class="cells" style="--n:5"><div v-for="(n,j) in s" :key="j" :class="active(j)?'on':'dim'"><small>键 {{j}}</small>{{j===4?'ln 2':n}}<small>{{active(j)?'可见':j>=limit?'越界':'遮住'}}</small></div></div>
    <div v-for="(x,j) in p" :key="j" class="prob"><small>键 {{j}}</small><div class="track"><div :style="{width:100*x+'%'}"/></div><span>{{f(x)}}</span></div>
    <div class="result" aria-live="polite">输出 ({{o.map(f).join('，')}})。{{limit?'每个条形给出对应值向量的权重。':'整行没有可见键，采用空行约定。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';
.prob{display:grid;grid-template-columns:3em 1fr 5em;gap:.4rem;align-items:center}.prob span{text-align:right;font-size:.88rem}.prob .track{margin:.22rem 0}
</style>
