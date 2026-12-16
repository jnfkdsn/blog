<script setup>
import {computed,ref} from 'vue'
import data from '../../../../../examples/inference-systems/results/mixed.json'
const order=ref('AB'), mode=ref('both')
const current=computed(()=>data[order.value+'-'+mode.value])
const modes={both:'计分并续写',next:'只续写',score:'只计分，保留 KV',short:'只计分，省去末项'}
function purpose(i){
  const p=current.value.plan
  const use=Object.keys(p.next).filter(k=>p.next[k]===i).map(k=>k+' 续写')
  if(p.score.some(x=>x[2]===i)) use.push('给 B1 计分')
  return use.join('、')||'只更新 KV'
}
</script>
<template>
<figure class="rowmap">
  <div class="controls"><b>请求顺序</b>
    <button type="button" v-for="v in ['AB','BA']" :key="v" :aria-pressed="order===v" @click="order=v">{{v[0]}} → {{v[1]}}</button>
  </div>
  <div class="controls"><b>B 的目标</b>
    <button type="button" v-for="(title,k) of modes" :key="k" :aria-pressed="mode===k" @click="mode=k">{{title}}</button>
  </div>
  <div aria-live="polite" class="panel">
    <div class="label">行号与查询 ↓　可见键 →</div>
    <div class="matrix" :style="{'--cols':current.layout.keys.length}">
      <span></span>
      <b v-for="k of current.layout.keys" :key="k.join('')">{{k.join('')}}</b>
      <template v-for="([r,p],i) in current.plan.rows" :key="i">
        <b>{{i}} · {{r}}{{p}}</b>
        <span v-for="(v,j) in current.layout.mask[i]" :key="j" :class="v?r:''">{{v?'●':'·'}}</span>
      </template>
    </div>
    <div v-for="([r,p,t],i) in current.plan.rows" :key="i" class="use">
      <b>行 {{i}} · {{r}}{{p}}</b><span>输入 {{t}}</span><strong>{{purpose(i)}}</strong>
    </div>
    <div class="readout">
      <span v-for="r in ['A','B'].filter(r=>r in current.next_ids)" :key="r">{{r}} 选出 {{current.next_ids[r]}}</span>
      <span v-if="current.score!==undefined">B1 对数概率 {{current.score.toFixed(5)}}</span>
    </div>
  </div>
  <figcaption>A3 是 A 的位置 3。圆点表示可读。数字取自两层模型的八次运行，所有续写在本轮取最高分。</figcaption>
</figure>
</template>
<style scoped>
.rowmap{margin:24px 0;font-size:14px;line-height:1.6}
.controls,.readout{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0}
.controls b{margin-right:4px}
button{padding:6px 9px;border:1px solid var(--vp-c-divider);border-radius:7px;line-height:1.6}
button[aria-pressed=true]{color:var(--vp-c-brand-1);border-color:var(--vp-c-brand-2);background:var(--vp-c-brand-soft);font-weight:600}
.panel{margin:14px 0 8px;padding:14px;background:var(--vp-c-bg-soft);border-radius:12px}
.matrix{display:grid;grid-template-columns:4.4em repeat(var(--cols),minmax(0,1fr));gap:3px;text-align:center;margin:4px 0 14px}
.matrix>*{line-height:2.25;border-radius:4px}
.matrix span{background:var(--vp-c-bg);color:var(--vp-c-text-3)}
.matrix span:first-child{background:none}
.matrix .A{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1)}
.matrix .B{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1)}
.use{display:grid;grid-template-columns:5.2em 4.5em 1fr;gap:3px;border-top:1px solid var(--vp-c-divider);padding:7px 0}
.readout{gap:4px 15px;color:var(--vp-c-brand-1);font-weight:bold}
.label,figcaption{color:var(--vp-c-text-2);font-size:13px}
@media(max-width:450px){.rowmap{font-size:12px}.panel{padding:9px}.matrix{grid-template-columns:3.6em repeat(var(--cols),minmax(0,1fr))}.use{grid-template-columns:4.6em 4em 1fr}}
</style>
