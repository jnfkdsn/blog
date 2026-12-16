<script setup>
import {computed, ref} from 'vue'
const mode=ref('Top-p'), temp=ref(1), prefix=ref('始')
const rows={'始':[['甲',.50],['乙',.30],['止',.20]], '甲':[['止',.42],['乙',.33],['甲',.25]], '乙':[['止',.90],['甲',.10]]}
const sum = xs=>xs.reduce((x,y)=>x+y,0)
const data=computed(()=>{
  const row=rows[prefix.value]
  const w=row.map(([,p])=>p**(1/temp.value))
  const dist=w.map(v=>v/sum(w))
  const keep=mode.value==='全部'?w.length:mode.value==='Top-k'?2:dist.findIndex((_,i)=>sum(dist.slice(0,i+1))>=.74)+1
  return row.map(([word,p],i)=>({word,p,adjusted:dist[i],kept:i<keep,q:i<keep?w[i]/sum(w.slice(0,keep)):0}))
})
</script>
<template>
  <figure class="lm-fig sampler">
    <div class="choices"><span>已写</span>
      <button type="button" v-for="(_,h) in rows" :key="h" :aria-pressed="prefix===h" @click="prefix=h">{{h==='始'?'还没写':h}}</button>
    </div>
    <div class="choices">温度
      <button type="button" v-for="t in [.5,1,2]" :key="t" :aria-pressed="temp===t" @click="temp=t">{{t}}</button>
    </div>
    <div class="choices">
      <button type="button" v-for="m in ['全部','Top-k','Top-p']" :key="m" :aria-pressed="mode===m" @click="mode=m">{{m}}{{m==='Top-p'?' 0.74':m==='Top-k'?' 2':''}}</button>
    </div>
    <div class="band" aria-live="polite">
      <div class="cols"><span>词</span><span>原概率</span><span>调温后</span><span>实抽概率</span></div>
      <div v-for="r in data" class="cols" :key="r.word">
        <b>{{r.word}}</b>
        <span v-for="(v,i) in [r.p,r.adjusted,r.q]" :key="i">{{i===2 && !r.kept?'剔除':v.toFixed(3)}}
          <span class="linebar"><i :style="{width:100*v+'%'}"></i></span>
        </span>
      </div>
    </div>
    <figcaption>每行从左到右看同一候选。先把温度改成 2，检查第三项何时被纳入。再把前缀换成乙，观察同一门槛允许几种后续。</figcaption>
  </figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.cols{display:grid;grid-template-columns:.48fr 1fr 1fr 1.18fr;text-align:center;gap:7px;font-size:14px;align-items:center}
.cols:first-child{font-size:13px;color:var(--quiet)}
.cols+.cols{margin-top:12px}
.cols .linebar{margin-top:4px}
.cols span:last-child i{background:var(--blue)}
@media(max-width:375px){.cols,.cols:first-child{font-size:12px;gap:4px}}
</style>
