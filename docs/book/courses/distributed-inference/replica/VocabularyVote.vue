<script setup>
import "./replica.css"
import { ref, computed } from "vue"
const which=ref(0), global=ref(true)
const scores=[[-4,-1,-1,-1,-3],[4,3.98,2,0,-1],[1,1,0,3,2]]
const values=computed(()=>scores[which.value])
const pairs=computed(()=>[values.value.slice(0,3),values.value.slice(3)].map((a,i)=>{
 const score=Math.max(...a), id=a.indexOf(score)
 return {score,id,index:id+3*i}
}))
const key=x=>global.value?x.index:x.id
const best=computed(()=>[...pairs.value].sort((a,b)=>b.score-a.score||key(a)-key(b))[0])
const order=computed(()=>values.value.map((v,i)=>i).sort((a,b)=>values.value[b]-values.value[a]||a-b))
</script>
<template>
  <figure class="di" data-demo="VocabularyVote">
<div class="choose"><button v-for="(name,i) in ['跨片并列','前两名在左','右侧胜出']" :key="name" :aria-pressed="which===i" @click="which=i">{{name}}</button></div>
<div class="pair">
 <div v-for="(p,r) in pairs" :key="r" :class="{active:best===p}">
  <b>编号 {{r?'3、4':'0、1、2'}}</b><br>
  分数 {{(r?values.slice(3):values.slice(0,3)).join('，')}}<br>提名 {{p.index}} · 本地 {{p.id}}
 </div>
</div>
<div class="choose"><button :aria-pressed="global" @click="global=!global">并列时按{{global?'全局':'本地'}}编号</button></div>
<div class="state" :class="best.index===order[0]?'active':'bad'">选出 {{best.index}}　{{best.index===order[0]?'正确':'错误，混用了两套编号'}}</div>
<div class="readout" aria-live="polite">真实前两名 {{order[0]}}、{{order[1]}}，相差 {{+(values[order[0]]-values[order[1]]).toFixed(2)}}。两份提名的分差是 {{+Math.abs(pairs[0].score-pairs[1].score).toFixed(2)}}。</div>
<figcaption>切换一张五项的小词表。只改变并列规则不会改变最高分本身。</figcaption>
  </figure>
</template>
