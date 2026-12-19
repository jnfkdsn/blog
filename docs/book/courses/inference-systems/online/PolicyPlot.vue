<script setup>
import {computed,ref} from 'vue'
import '../performance/panels.css'
import data from '../../../../../examples/inference-systems/results/online/panel.json'
const name=ref('code'),metric=ref('flow')
const metrics={flow:'总流时间 · ms',gap:'最长间隔 · ms',ttft:'平均首项 · ms',end:'最后交付 · ms',window:'首秒交付数',extra:'重算行',queue:'轮首未完成峰值',peak:'峰值页'}
const names=['直线','查表','实测一','实测二','实测三']
const series=computed(()=>Object.entries(data[name.value]).map(([key,v])=>[key,v.map(x=>x[metric.value])]))
const max=computed(()=>Math.max(1,...series.value.flatMap(x=>x[1])))
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(title,n) in {wave:'等间隔 · 18 条',code:'Azure 代码 · 12 条'}" :key="n" :aria-pressed="name===n" @click="name=n">{{title}}</button>
      </div>
      <label class="line">比较指标
        <select v-model="metric"><option v-for="(title,m) in metrics" :key="m" :value="m">{{title}}</option></select>
      </label>
      <div v-for="([key,values]) in series" :key="key" class="group">
        <b>{{ {fifo:'按到达顺序',decode:'在途解码优先',four:'仅前四条'}[key] }}</b>
        <div class="row" v-for="(v,i) in values" :key="i">
          <span>{{names[i]}}</span><span class="base"><span :class="{real:i>=2}" :style="{width:(100*v/max)+'%'}"></span></span>
          <span>{{v.toLocaleString('en-US')}}</span>
        </div>
      </div>
    </div>
    <figcaption>各栏从零起算，同一指标共用尺度。每种策略上方两条为预测，实色三条为各自按执行次序记录的独立实跑。选择“重算行”观察减少重算与缩短等待是否一致。</figcaption>
  </figure>
</template>
<style scoped>
select{background:var(--vp-c-bg);color:var(--vp-c-text-1);padding:5px 10px;border:1px solid var(--vp-c-divider);border-radius:6px;appearance:auto;max-width:100%}
.group{margin-top:12px}
.row{display:grid;grid-template-columns:3.5em 1fr 6.5em;gap:7px;text-align:right;align-items:center}
.base{background:var(--vp-c-divider);height:9px}
.base span{display:block;height:100%;background:repeating-linear-gradient(120deg,var(--vp-c-text-2) 0 3px,transparent 3px 5px)}
.base .real{background:var(--vp-c-brand-1)}
</style>
