<script setup>
import {computed,ref} from 'vue'
import './trace.css'
const end=ref(7)
const f=[0,1,4,0,0,2,0,5,1]
const ps=f.map((_,j)=>f.slice(0,j+1).reduce((s,x)=>s+x,0))
const ts=f.map((_,j)=>f.slice(0,j+1).reduce((s,x,i)=>s+i*x,0))
const pos=i=>8+22*(i-2)
const height=y=>18+(10-y)*1.9
const v=(l,x)=>l.b-l.s*x
const steps=computed(()=>{
  const all=[], q=[], rows=[]
  for(let j=2;j<=end.value;j++){
    const x=ps[j]
    const candidates=Array.from({length:j-1},(_,i)=>i+1)
    const gain=s=>s*(ps[j-1]-ps[s-1])
    const best=Math.max(...candidates.map(gain))
    const first=candidates.find(s=>gain(s)===best)
    const line={s:j,b:j*ps[j-1]-best}
    all.push(line)
    const back=[],front=[]
    while(q.length>=2) {
      const b=q[q.length-1],a=q[q.length-2]
      if((b.b-a.b)*(j-b.s)<(line.b-b.b)*(b.s-a.s))break
      back.push(q.pop().s)
    }
    q.push(line)
    while(q.length>1 && v(q[1],x)<v(q[0],x))front.push(q.shift().s)
    const win=q[0]
    rows.push({line,front,back,first,x,win,q:q.map(l=>l.s)})
  }
  const row=rows.at(-1)
  const first=rows[row.win.s-2].first
  return {...row,all,first,cost:ts[end.value]+v(row.win,row.x)}
})
const color=l=>l.s===steps.value.win.s?'var(--sea)':steps.value.back.includes(l.s)?'var(--sand)':steps.value.front.includes(l.s)?'var(--blue)':'var(--vp-c-text-3)'
</script>
<template>
<figure class="restore-fig hull">
  <strong>放第二份快照时，每个切点对应哪一条线？</strong>
  <div class="opts" role="group" aria-label="选择子问题的末端">
    末端 j <button v-for="j in [2,3,4,5,6,7,8]" :key="j" :aria-pressed="j===end" @click="end=j">{{j}}</button>
  </div>
  <div>上排为位置，下排为频次。两个绿色位置是最优快照。</div>
  <div class="cells">
    <div v-for="i in 8" :key="i" :class="{'teal':i===steps.first||i===steps.win.s, future:i>end}">{{i}}<br>{{f[i]}}</div>
  </div>
  <svg viewBox="0 0 304 185" role="img" aria-label="斜率为负的候选直线与竖直查询线，绿点是此次最低值">
    <line :x1="pos(steps.x)" :x2="pos(steps.x)" y1="14" y2="164" stroke="currentColor" stroke-dasharray="3 3"/>
    <g v-for="l in steps.all" :key="l.s">
      <line :x1="pos(Math.max(2,(l.b-10)/l.s))" :y1="height(Math.min(10,v(l,2)))" :x2="pos(14)" :y2="height(v(l,14))" :stroke="color(l)" :stroke-width="l.s===steps.win.s?2.5:1.3"/>
      <title>位置 {{l.s}}，直线 {{l.b}} − {{l.s}}x</title>
    </g>
    <circle :cx="pos(steps.x)" :cy="height(v(steps.win,steps.x))" r="4.5" fill="var(--sea)" stroke="var(--vp-c-bg)" stroke-width="1.5"/>
    <text :x="pos(steps.x)" y="11" font-size="11" text-anchor="middle" fill="currentColor">x={{steps.x}}</text>
    <line x1="8" x2="283" y1="164" y2="164" stroke="currentColor"/>
    <text v-for="n in [2,4,6,8,10,12,14]" :key="n" :x="pos(n)" y="178" text-anchor="middle" font-size="11" fill="currentColor">{{n}}</text>
    <text x="290" y="178" fill="currentColor" font-size="11">x</text>
  </svg>
  <div>各候选 s 在查询处的值</div>
  <div class="cells">
    <div v-for="l in steps.all" :key="l.s" :class="{'teal':l.s===steps.win.s, gold:steps.back.includes(l.s),blue:steps.front.includes(l.s)}">{{l.s}}<br>{{v(l,steps.x)}}</div>
  </div>
  <div class="note" aria-live="polite">
    加入 {{end}}，队尾移除 {{steps.back.join('、') || '无'}}，队首移除 {{steps.front.join('、') || '无'}}。队列剩 {{steps.q.join('、')}}。<br>
    选择 {{steps.win.s}}，向左回溯到 {{steps.first}}。成本 {{ts[end]}} + ({{v(steps.win,steps.x)}}) = {{steps.cost}}。
  </div>
  <figcaption>横轴是累计请求数，纵向比较直线值，越低越好。图中保留已经离队的线供核对。橙色、蓝色标出本轮从队尾、队首删除的候选。切换 3 和 4 可见查询点不动，切到 7 可见两端都删除。</figcaption>
</figure>
</template>
<style scoped>
.hull svg{max-width:440px;margin:.6rem auto}
.future{opacity:.43}
.hull .cells{font-size:.82rem}
</style>
