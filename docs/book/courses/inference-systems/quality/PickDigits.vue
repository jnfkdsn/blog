<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const n = ref(4)
const data = [['2616',-1.1753],['2636',-3.5901],['7636',-9.0354],['2596',-2.1621],['2616',-1.1753],['2616',-1.1753],['2616',-1.1753],['2615',-3.6253]]
const pool = computed(()=>data.slice(0,n.value).map(([a,s])=>({a,s,ok:+a%9===4,v:data.slice(0,n.value).filter(t=>t[0]===a).length})))
function best(f) {
  return pool.value.reduce((p,q)=>f(p)>=f(q)?p:q).a
}
const winners = computed(()=>[best(x=>x.s),best(x=>x.v),best(x=>x.ok?x.s: -100+x.s)])
</script>

<template>
  <figure class="restore-fig">
    <strong>44 × 59 · 依次加入候选</strong>
    <div class="opts"><button v-for="k in 8" :key="k" :aria-pressed="k===n" :aria-label="'前 '+k+' 份'" @click="n=k">{{k}}</button></div>
    <div class="line"><small>答案</small><small>对数概率</small><small>余数</small><small>票数</small></div>
    <div v-for="(x,j) in pool" :key="j" class="line"><b>{{ x.a }}</b><span>{{x.s.toFixed(3)}}</span><span :class="x.ok?'teal':''">{{ (+x.a)%9 }}</span><span>{{ x.v }}</span></div>
    <div class="decisions" aria-live="polite"><div v-for="(m,i) in ['最高概率','投票','先验算']" :key="m" :class="winners[i]==='2596'?'teal':'gold'">{{m}}<br><b>{{winners[i]}}</b> {{ winners[i]==='2596'?'对':'错' }}</div></div>
    <figcaption>温度 2.5。高亮余数 4。票数按当前答案出现次数统计。选择时只用前面已出现的行，选完才与 2596 比较。</figcaption>
  </figure>
</template>

<style scoped>
.line{display:grid;grid-template-columns:1fr 1.25fr .8fr .7fr;align-items:center;text-align:center;padding:.18rem 0;border-bottom:1px solid var(--vp-c-divider)}
.decisions{display:grid;grid-template-columns:repeat(auto-fit,minmax(4.2rem,1fr));gap:.25rem;margin-top:.8rem}
.decisions>div{text-align:center;border-radius:.45rem;padding:.4rem 0;font-size:.8rem}
</style>
