<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
// results/hybrid/scores.json · 两次输出均按直接命中作参照
const trials=[
  {"label":"直接命中","desc":"三组递推快照均由 A 提供。","rows":[{"ties":"220","tv":"0.000000","count":"0"},{"ties":"317","tv":"0.000000","count":"0"}]},
  {"label":"补存以后","desc":"组 0、2 沿用 A，组 1 取自 B。","rows":[{"ties":"220、845","tv":"0.009320","count":"198,826"},{"ties":"13、317","tv":"0.010705","count":"198,859"}]},
  {"label":"只换回组 1","desc":"把 B 提供的六层换回 A 的副本。","rows":[{"ties":"220","tv":"0.000000","count":"0"},{"ties":"317","tv":"0.000000","count":"0"}]},
  {"label":"清空卷积","desc":"清零全部 18 层的卷积窗口。","rows":[{"ties":"806","tv":"0.062160","count":"243,517"},{"ties":"13、314","tv":"0.049295","count":"239,170"}]},
  {"label":"清空矩阵","desc":"清零全部 18 层的递推矩阵。","rows":[{"ties":"220","tv":"0.355388","count":"247,138"},{"ties":"383","tv":"0.503636","count":"247,544"}]},
  {"label":"从头计算","desc":"重新计算 C 的全部 771 行。","rows":[{"ties":"220、845","tv":"0.008204","count":"202,919"},{"ties":"13、317","tv":"0.007978","count":"196,870"}]}
]
const chosen=ref(1)
const step=ref(1)
const trial=computed(()=>trials[chosen.value])
const score=computed(()=>trial.value.rows[step.value])
</script>

<template>
<figure class="ve hy" data-demo="ScoreTrace">
<div class="controls"><button v-for="(r,i) in trials" :key="i" :aria-pressed="chosen===i" @click="chosen=i">{{r.label}}</button></div>
<div class="hy-note" aria-live="polite">{{trial.desc}}</div>
<div class="controls"><button v-for="(s,i) in ['C 的末行','追加 6602']" :key="i" :aria-pressed="step===i" @click="step=i">{{s}}</button></div>
<div aria-live="polite">
  <div class="hy-grid"><b>直接命中最高分编号<br/>{{trials[0].rows[step].ties}}</b><b class="hy-ok">本次最高分编号<br/>{{score.ties}}</b></div>
  <div class="hy-row"><strong>原始分数不同</strong><span class="hy-value">{{score.count}} / 248,320</span></div>
  <div class="hy-band"><span class="hy-warm" :style="{flex:Number(score.count.replaceAll(',',''))}"></span><span class="hy-teal" :style="{flex:248320-Number(score.count.replaceAll(',',''))}"></span></div>
  <div class="hy-row"><span>总变差距离</span><strong>{{score.tv}}</strong></div>
</div>
<figcaption>橙色代表分数发生变化的词表项，绿色代表相同的词表项。两行分数都在限制输出之前采集，最高分若并列就列出全部编号。</figcaption>
</figure>
</template>
