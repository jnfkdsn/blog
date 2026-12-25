<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const at=ref(98), fallback=ref(false)
const ids = [0,1,2,3,4,5,6,7,1,3,3,6,1,6,1,1,0,0,0,0,0,0,0]
const best = [3946,5383,7310,2065,2728,6956,8262,1890,5383,4224,2064,9977,5369,3577,5369,5429,3946,3956,3956,3956,3956,3956,3956]
const correct=[3956,5429,7310,2064,2728,6956,3577,1890]
const n=computed(()=>Math.min(ids.length,Math.floor(at.value/5)))
const jobs=computed(()=>correct.map((answer,i)=>{
  const sofar=ids.slice(0,n.value)
  const active=sofar.lastIndexOf(i)
  const choice=best[active]
  const finished=ids.lastIndexOf(i)<n.value
  const show=active>=0 && (finished||fallback.value)
  return {i,choice,finished,show,ok:choice===answer,count:sofar.filter(x=>x===i).length}
}))
</script>

<template>
  <figure class="restore-fig">
    <strong>第十组 · 动态追加的交付时刻</strong>
    <div class="opts"><button :aria-pressed="!fallback" @click="fallback=false">等到停止</button><button :aria-pressed="fallback" @click="fallback=true">允许回退</button></div>
    <label>截止时刻 {{at}}<input type="range" min="0" max="120" step="1" v-model.number="at"></label>
    <div v-if="n<ids.length">已验 {{n}} 份。第 {{ids[n]}} 号题的下一份进度 {{at%5}}/5。</div><div v-else>23 份已验完，全部停止。</div>
    <div class="row"><small>题号</small><small>已验</small><small>胜者</small><small>截止时</small></div>
    <div v-for="j in jobs" :key="j.i" class="row"><span>{{j.i}}</span><span>{{j.count}}</span><span>{{j.choice || '—'}}</span><span :class="j.show ? j.ok?'teal':'gold':'blue'">{{j.show?(j.ok?'正确':'错误'):'未交'}}</span></div>
    <div aria-live="polite" class="note">交付 {{jobs.filter(j=>j.show).length}} 题，按时答对 {{jobs.filter(j=>j.show&&j.ok).length}} 题。</div>
    <figcaption>每五个时间单位完成一次验证。表中胜者只使用当时已验证的答案。对错由事后判卷填入。</figcaption>
  </figure>
</template>

<style scoped>
.row{display:grid;grid-template-columns:.8fr .8fr 1fr 1fr;align-items:center;text-align:center;padding:.16rem 0;border-bottom:1px solid var(--vp-c-divider)}.row span:last-child{border-radius:.25rem}
</style>
