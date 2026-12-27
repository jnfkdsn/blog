<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const d=ref(2),gap=ref(80)
const rows=computed(()=>{
 const r=[]
 for(let i=0;i<6;i++){
  let a=Math.max(i?r[i-1].a+gap.value:0,i>=d.value?r[i-d.value].e:0)
  let c=Math.max(a+300,i?r[i-1].e:0)
  r.push({a,c,e:c+120})
 }
 return r
})
const pos=x=>x/25.2+'%'
</script>
<template>
<figure class="ker cs-ringtime">
 <div class="panel">
  <div class="top">缓冲槽从搬入到释放的时间<span class="label">周期 · 假设单个按序消费者</span></div>
  <div class="options"><button v-for="i in 5" :aria-pressed="d===i" @click="d=i">{{i}} 个槽</button></div>
<div class="line">发起间隔 {{gap}}<input aria-label="最小发起间隔" v-model.number="gap" min="40" max="200" step="20" type="range"></div>
<div class="note">搬运 300 · 等待消费 · 消费 120</div>
<div v-for="(t,i) in rows" class="time" :key="i"><small>槽 {{i%d}}</small><div class="track"><i :style="{left:pos(t.a),width:pos(300)}"/><b :style="{left:pos(t.c),width:pos(120)}"/></div><span>{{t.e}}</span></div>
  <div class="answer" aria-live="polite">六块完成用 {{rows[5].e}} 周期。消费开始后累计空等 {{rows[5].e-1020}} 周期，稳态每块至少用 {{Math.max(120,gap,420/d)}} 周期。</div>
 </div>
 <figcaption>每一行对应一块输入。蓝绿色段为在途搬运，暖色段为消费。两段之间若有间隙，这个槽仍不能交给下一块。</figcaption>
</figure>
</template>
<style scoped>
.time{display:grid;grid-template-columns:2.5em 1fr 3em;align-items:center;margin:6px 0}.track{height:15px;position:relative;background:var(--vp-c-bg-soft)}.time span{text-align:right}.track i,.track b{position:absolute;height:100%;background:var(--ac)}.track b{background:var(--amber)}
</style>
