<script setup>
import { computed, ref } from 'vue'
import '../recovery/trace.css'
const pick=ref(0)
const deadline=ref(100)
const logs=[
  [[18,19,20],[32,52],[38,108],[92]],
  [[18,19,39],[24,36],[57,95],[112]]
]
const names=['B','C','V','D']
const jobs=computed(()=>logs[pick.value].map((time,i)=>{
  const start=[0,10,0,10][i],limit=[30,30,deadline.value,100][i],delay=time.at(-1)-start
  return {id:names[i],start,time,end:start+limit,delay,ok:delay<=limit}
}))
const ok=computed(()=>jobs.value.filter(x=>x.ok).map(x=>x.id).join('、'))
const x=t=>24+2.25*t
</script>
<template>
  <figure class="restore-fig">
    <strong>客户端收件时刻与完整请求的期限</strong>
    <div class="opts">
      <button v-for="(s,i) in ['方案一','方案二']" :key="s" :aria-pressed="pick===i" @click="pick=i">{{ s }}</button>
    </div>
    <label>V 允许等待 {{ deadline }} ms
      <input type="range" v-model.number="deadline" min="85" max="115">
    </label>
    <svg viewBox="0 0 312 172" role="img" aria-label="横轴为客户端时钟，竖线为每个请求的交付期限，空心表示尚未完成，实心表示全部收齐">
      <g font-size="12" fill="currentColor">
        <g v-for="tick in [0,30,60,90,120]" :key="tick">
          <text :x="x(tick)" y="166" text-anchor="middle">{{ tick }}</text>
          <path :d="'M'+x(tick)+' 2v148'" stroke="currentColor" opacity=".15"/>
        </g>
        <g v-for="(j,i) in jobs" :key="i" :transform="'translate(0 '+(20+36*i)+')'">
          <text x="4" y="4">{{ j.id }}</text>
          <path :d="'M'+x(j.start)+' 0H'+x(j.end)" stroke="var(--blue)" opacity=".23" stroke-width="9"/>
          <path :d="'M'+x(j.end)+' -13v26'" stroke="var(--blue)" stroke-width="2"/>
          <circle v-for="(t,k) in j.time.slice(0,-1)" :key="k" :cx="x(t)" :cy="i===0?(k===0?-10:10):0" r="4" fill="var(--vp-c-bg)" stroke="currentColor"/>
          <circle :cx="x(j.time.at(-1))" cy="0" r="5" :fill="j.ok?'var(--sea)':'var(--sand)'"/>
        </g>
      </g>
    </svg>
    <div aria-live="polite" class="note">按时完成 {{ ok||'无' }}。V 实际等待 {{ jobs[2].delay }} ms。</div>
    <figcaption>横轴单位为毫秒。蓝条从到达画到期限。空心点为未完成时的通知，实心点为合格结果到齐。B 的两次文档 1 通知上下错开。</figcaption>
  </figure>
</template>
