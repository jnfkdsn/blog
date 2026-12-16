<script setup>
import {computed, ref} from 'vue'
import raw from '../../../../../examples/inference-systems/results/qwen3.txt?raw'
import './panels.css'
const runs = raw.trim().split('\n').map(s=>JSON.parse(s)).slice(2)
const batch = ref(1)
const median = a => {
  const s = [...a].sort((x,y)=>x-y)
  return (s[Math.floor((s.length-1)/2)] + s[Math.floor(s.length/2)])/2
}
const base = median(runs.filter(r=>r.key==='d1x128').flatMap(r=>r.ms))
const rows = computed(()=>[128,1024,4096].map(history=>{
  const trials = runs.filter(r=>r.key==='d'+batch.value+'x'+history)
  const ms = trials.flatMap(r=>r.ms||[])
  const pred = base*(3281.5+batch.value*history*112/1024)/3295.5
  return { history, pred, ms, med: ms.length ? median(ms) : null }
}))
const pos = v => ((v-25)/50*100)+'%'
</script>

<template>
  <figure class="perf latency-plot">
    <div class="sheet">
      <div class="opts" role="group" aria-label="选择解码批量">
        <button type="button" v-for="b in [1,4,8]" :key="b" :aria-pressed="batch===b" @click="batch=b">{{b}} 条请求</button>
      </div>
      <div class="legend"><span>● 正序</span><span>◆ 倒序</span><b>┆ 按读量预测</b></div>
      <div v-for="row in rows" :key="row.history" class="trial">
        <div class="line">
          <strong>历史 {{row.history}}</strong>
          <output>{{row.med ? '中位数 '+row.med.toFixed(2)+' ms' : '跳过测量'}}</output>
        </div>
        <template v-if="row.med">
          <div class="plot" aria-hidden="true">
            <span class="estimate" :style="{left:pos(row.pred)}"></span>
            <i v-for="(v,i) in row.ms" :key="i" :class="i<9?'early':'late'"
               :style="{left:pos(v), top:4+(i<9?0:32)+(i%9)*3+'px'}" :title="v.toFixed(2)+' ms'"></i>
          </div>
          <div class="ticks"><span v-for="n in [25,35,45,55,65,75]" :key="n">{{n}}</span></div>
          <div class="line"><span>预测 {{row.pred.toFixed(2)}} ms</span><span>相对误差 {{(100*Math.abs(row.pred/row.med-1)).toFixed(1)}}%</span></div>
        </template>
        <span v-else>仅 KV 就要 3584.875 MiB，加上预留量超出可用显存。</span>
      </div>
    </div>
    <figcaption>每行共用 25–75 ms 的时间轴。横向位置表示时间，纵向错开以便分辨样本。基准始终取 1 条请求、128 个历史位置。</figcaption>
  </figure>
</template>
<style scoped>
.trial{padding:4px 0;border-top:1px solid var(--vp-c-divider)}
.legend,.ticks{display:flex;justify-content:space-between;flex-wrap:wrap;font-size:12px;color:var(--vp-c-text-2)}
.legend{gap:3px 9px;justify-content:flex-start;padding:7px 0 11px}
.legend span:first-child{color:var(--vp-c-brand-1)}
.legend span:nth-child(2){color:var(--vp-c-warning-1)}
.plot{height:66px;position:relative;margin:0 7px;background:repeating-linear-gradient(to right,var(--vp-c-divider) 0 1px,transparent 1px 20%);border-right:1px solid var(--vp-c-divider)}
.plot i{position:absolute;width:7px;height:7px;margin-left:-3.5px;border:1px solid var(--vp-c-bg)}
.early{border-radius:50%;background:var(--vp-c-brand-1)}
.late{background:#cf8727;transform:rotate(45deg)}
.estimate{border-left:2px dashed var(--vp-c-text-1);position:absolute;height:100%}
</style>
