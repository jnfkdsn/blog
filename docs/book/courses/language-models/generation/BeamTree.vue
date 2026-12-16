<script setup>
import {ref,computed} from 'vue'
const width=ref(3), norm=ref(true), step=ref(2)
const tree={'':[['甲',.5],['乙',.3],['止',.2]],甲:[['止',.42],['乙',.33],['甲',.25]],乙:[['止',.9],['甲',.1]]}
function score(s,p){return norm.value?p**(1/s.length):p}
const trace=computed(()=>{
  let pool=[{s:'',p:1}], history=[]
  for(let round=1;round<=3;round++){
    const grown=pool.flatMap(({s,p})=>s.endsWith('止')?[{s,p}]:
      (tree[s]||[['止',1]]).map(([a,w])=>({s:s+a,p:p*w})))
    const ranked=grown.map(({s,p})=>({s,p,done:s.endsWith('止'),v:score(s,p),
      bound:norm.value?p**(1/3):p})).sort((a,b)=>b.v-a.v)
    pool=ranked.slice(0,width.value)
    const best=pool.find(x=>x.done)
    const open=pool.filter(x=>!x.done)
    const bound=Math.max(0,...open.map(x=>x.bound))
    const stop=best && best.v>=bound
    history.push({ranked,stop,best,bound})
    if(stop)break
  }
  return history
})
const i=computed(()=>Math.min(step.value,trace.value.length))
const now=computed(()=>trace.value[i.value-1])
</script>
<template>
<figure class="lm-fig beam-tree">
  <div class="choices">束宽
    <button v-for="n in [1,2,3]" :key="n" :aria-pressed="width===n" @click="width=n;step=2">{{n}}</button>
  </div>
  <div class="choices">
    <button v-for="(m,n) in ['累计概率','长度归一化']" :key="m" :aria-pressed="norm===!!n" @click="norm=!!n;step=2">{{m}}</button>
  </div>
  <div class="choices">轮次
    <button v-for="n in trace.length" :key="n" :aria-pressed="i===n" @click="step=n">{{n}}</button>
  </div>
  <div class="band" aria-live="polite">
    <div class="row"><span>分支</span><span>得分</span><span>状态</span><span>上界</span></div>
    <div v-for="(x,j) in now.ranked" :key="x.s" class="row" :class="{out:j>=width,finished:j<width&&x.done}">
      <span>{{x.s.length===1?'始':x.s.slice(0,-1)}}→{{x.s.slice(-1)}}</span>
      <span>{{x.v.toFixed(3)}}</span>
      <span>{{j>=width?'剪掉':x.done?'完成':'保留'}}</span>
      <span>{{x.done?'—':x.bound.toFixed(3)}}</span>
    </div>
    <div class="answer">{{now.stop?'束内可以停止，返回「'+now.best.s+'」。':now.best?'保留的前缀还有机会超过「'+now.best.s+'」。':'束内还没有完成的回答。'}}</div>
  </div>
  <figcaption>箭头右侧是路径末项。已结束的路径可以原样留到下一轮。按当前得分剪枝，只用保留项的上界判断停止。试试在第二轮把束宽从 3 降到 2，观察甲乙。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.row{display:grid;grid-template-columns:1.5fr 1fr 1fr 1fr;gap:3px;padding:6px 0;border-bottom:1px solid var(--edge);text-align:right}
.row span:first-child{text-align:left}
.out{color:var(--quiet)}
.out span:first-child{text-decoration:line-through}
.finished{color:var(--teal);font-weight:600}
@media(max-width:450px){.row{font-size:13px}}
</style>
