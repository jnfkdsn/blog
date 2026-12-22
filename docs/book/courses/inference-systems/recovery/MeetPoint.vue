<script setup>
import {computed,ref} from 'vue'
import './trace.css'
const match=ref(6), score=ref(false), even=ref(false), gap=ref(false)
const pool=[[0,2,6],[0,2,4],[0,2,3,5]]
const sets=computed(()=>pool.map(g=>g.filter(i=>!even.value || i%2===0)))
const limit=computed(()=>match.value - Number(score.value))
const result=computed(()=>{
  const rounds=[]
  let p=limit.value
  for(;;){
    const start=p
    const row=[start]
    for (const g of sets.value) {
      p=Math.max(...g.filter(x=>x<=p))
      row.push(p)
    }
    rounds.push(row)
    if(p===start)break
  }
  const direct = new Set(sets.value[0].filter(t=>t<=limit.value && sets.value.every(g=>g.includes(t))))
  const reach = new Set(direct)
  // Inputs 1,2 have been discarded. Score needs actual execution of the final input.
  for(let t=3;t<=match.value;t++)
    if(!(gap.value && t===5) && reach.has(t-1)) reach.add(t)
  return {rounds,direct,reach,p,last:Math.max(...reach)}
})
</script>
<template>
<figure class="restore-fig meet">
  <strong>从请求的上限查到共同恢复点</strong>
  <label class="slider">输入匹配到 {{match}}<input type="range" min="1" max="6" v-model.number="match" aria-label="匹配长度"></label>
  <div class="opts">
    <button :aria-pressed="score" @click="score=!score">末行要重算</button>
    <button :aria-pressed="even" @click="even=!even">起点限偶数</button>
    <button :aria-pressed="gap" @click="gap=!gap">缺输入 5</button>
  </div>
  <div class="row"><b>边界</b><span v-for="i in 7" :key="i">{{i-1}}</span></div>
  <div v-for="(group,k) of sets" :key="k" class="row">
    <b>{{['甲','乙','丙'][k]}}</b>
    <span v-for="i in 7" :key="i" :class="{blue:group.includes(i-1)&&i-1<=limit}">{{group.includes(i-1)?(i-1<=limit?'●':'○'):'·'}}</span>
  </div>
  <div class="row"><b>共同</b><span v-for="i in 7" :key="i" :class="{teal:result.direct.has(i-1)}">{{result.direct.has(i-1)?'直':'·'}}</span></div>
  <div class="row"><b>可达</b><span v-for="i in 7" :key="i" :class="result.direct.has(i-1)?'teal':result.reach.has(i-1)?'gold':''">{{result.direct.has(i-1)?'直':result.reach.has(i-1)?'算':'·'}}</span></div>
  <div class="rounds">依次经过甲、乙、丙
    <div v-for="(r,i) in result.rounds" :key="i">第 {{i+1}} 轮　{{r.join(' → ')}}</div>
  </div>
  <div class="note" aria-live="polite">输入匹配 {{match}} 项。查找上限 {{limit}}，最大直接起点 {{result.p}}。允许重放后最远到 {{result.last}}。{{result.last===match?(score?'可以算出末行。':'能恢复整段历史。'):'现有输入不足。'}}</div>
  <figcaption>实心点是允许的起点，空心点超出查找上限。可重读输入为 3–6，可移除 5。“直”可以直接使用，“算”需要重放。0 可从空状态启动。</figcaption>
</figure>
</template>
<style scoped>
.slider{display:block;margin:.65rem 0}
.row{display:grid;grid-template-columns:2.6em repeat(7,minmax(0,1fr));margin:.32rem 0;gap:.16rem;align-items:center}
.row span{border-radius:.34rem;text-align:center;padding:.17rem 0}
.rounds{margin-top:.8rem}
</style>
