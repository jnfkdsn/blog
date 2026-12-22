<script setup>
import { computed, ref } from 'vue'
import raw from '../../../../../examples/language-models/research/runs.csv?raw'
import swaps from '../../../../../examples/language-models/research/results/sensitivity.csv?raw'
import './research.css'

const parse = csv => csv.trim().split('\n').slice(1).map(line => line.split(','))
const rows = parse(raw).filter(r=>r[0]==='rw').map(r=>({k:+r[1], n:+r[2], loss:+r[8]}))
const winners = Array.from({length:9},(_,k)=>rows.filter(r=>r.k===k).sort((a,b)=>a.loss-b.loss)[0])
const tests = parse(swaps).filter(r=>r[0]==='rw').map(r=>({
  id:r[1], old:+r[2], next:+r[3], gap:+r[4],
  a:+r[7], b:+r[6], pred:+r[8], pick:+r[9], regret:+r[10]
}))
const base=tests[0]
const current=ref('base')
const test=computed(()=>tests.find(t=>t.id===current.value))
const fmt = (n,digits=2)=>(n/1e6).toFixed(digits)
const x = k => 66 + 50*k
const y = n => 279 - (Math.log2(n/1e6)-3.7)*39
const line = t => [0,8].map(k=>[x(k),y(1e6*2**(t.b+t.a*k))].join(',')).join(' ')
const threshold=Math.sqrt(611958784*901726208)
</script>

<template>
  <figure class="lm-study fc">
    <b>RefinedWeb · 用前八档预测第 8 号档</b>
    <div class="label">选一个预算档，把最优点换成损失次低的点。</div>
    <div class="switch">
      <button v-for="t in tests" :key="t.id" :aria-pressed="current===t.id" @click="current=t.id">{{t.id==='base'?'原始':t.id+' 档'}}</button>
    </div>
    <div class="label">模型规模（百万参数，对数轴）</div>
    <svg viewBox="0 0 515 323" role="img" :aria-label="'前八档拟合线与第 8 号档的外推。预测 '+fmt(test.pred)+' 百万参数，实测最低点 '+fmt(winners[8].n)+' 百万参数'">
      <rect :x="x(8)-23" y="8" width="46" height="277" rx="7" fill="var(--soft)" />
      <g v-for="n in [16,32,64,128,256,512,1024]" :key="n">
        <line x1="58" x2="493" :y1="y(n*1e6)" :y2="y(n*1e6)" stroke="var(--edge)"/>
        <text x="51" text-anchor="end" :y="y(n*1e6)+6">{{n}}</text>
      </g>
      <polyline v-if="current!=='base'" :points="line(base)" fill="none" stroke="var(--faint)" stroke-dasharray="6 5" stroke-width="2.5" />
      <polyline :points="line(test)" stroke="var(--active)" fill="none" stroke-width="3" />
      <g v-for="p in winners" :key="p.k">
        <text :x="x(p.k)" y="309" text-anchor="middle">{{p.k}}</text>
        <circle v-if="p.k<8" :cx="x(p.k)" :cy="y(p.n)" r="6.3" :fill="current===String(p.k)?'var(--vp-c-bg)':'var(--select)'" stroke="var(--select)" stroke-width="2"/>
        <rect v-else :x="x(8)-7" :y="y(p.n)-7" width="14" height="14" fill="var(--select)" />
      </g>
      <g v-if="current!=='base'">
        <line :x1="x(+current)" :y1="y(test.old)" :x2="x(+current)" :y2="y(test.next)" stroke="var(--warn)" stroke-width="2" />
        <circle :cx="x(+current)" :cy="y(test.next)" fill="var(--warn)" r="6"/>
      </g>
      <circle :cx="x(8)" :cy="y(test.pred)" r="8" fill="var(--vp-c-bg)" stroke="var(--active)" stroke-width="4"/>
    </svg>
    <div class="key">
      <span>● 实测最优点</span><span>■ 留出档最优点</span>
      <span class="fit">━ 拟合与外推　○ 预测</span>
      <span v-if="current!=='base'" class="alt">● 替代点</span>
    </div>
    <div class="readout" aria-live="polite">
      <div v-if="current!=='base'">第 {{current}} 号档　{{fmt(test.old)}} → {{fmt(test.next)}} M<br>两点损失相差 {{test.gap.toFixed(7)}}，虚线为原拟合。</div>
      <div v-else>每档都用损失最低的尺寸。阴影区不参与拟合。</div>
      <div>增长指数 {{test.a.toFixed(4)}}，预测 <b>{{fmt(test.pred)}} M</b></div>
      <div>选择 <b>{{fmt(test.pick)}} M</b>，损失增量 {{test.regret.toFixed(5)}}</div>
    </div>
    <figcaption>横轴是预算档号，每向右一档预算翻倍。预测跨过 {{fmt(threshold)}} M 时，距离最近的候选就在 612 M 和 902 M 之间切换。M 表示百万参数。</figcaption>
  </figure>
</template>

<style scoped>
.fc .label{margin:5px 0}
.fc .switch{margin:10px 0 14px}
.fc button{font-variant-numeric:tabular-nums}
.fc svg{display:block;width:100%;max-width:570px;margin:auto}
.fc text{font-size:19px;fill:var(--faint)}
.fc .key{display:flex;flex-wrap:wrap;gap:2px 13px;margin:5px 0 12px;color:var(--select)}
.fc .fit,.fc .readout b{color:var(--active)}
.fc .alt{color:var(--warn)}
.fc .readout>div+div{margin-top:5px}
</style>
