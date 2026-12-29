<script setup>
import {ref,computed} from 'vue'
const expanded=ref(true), rule=ref(false)
const columns=['direct','before','spare','after']
const hit=computed(()=>!expanded.value||rule.value)
const groups=[99,100,101].map(t=>[97,98,99,100,101].map(u=>({t,u})))
const label=(k,b)=>k===3||b.u>=b.t?'无保证':hit.value&&b.t===100?'已消除':'未消除'
</script>

<template>
  <section class="bench device-plot domain study" aria-label="交叉切换限幅表示和最小值传递规则">
    <div class="bar"><button v-for="(v,k) in ['保留限幅','提前展开']" :key="v" :aria-pressed="Number(expanded)===k" @click="expanded=k===1">{{v}}</button>
     <label><input v-model="rule" type="checkbox">传播 minsi</label>
    </div>
    <small>每条路径 15 处。每组五格按上界 97 到 101 排列。</small>
    <div class="blocks">
     <div></div><strong v-for="n in [99,100,101]" :key="n">t={{n}}</strong>
     <template v-for="(name,k) in columns" :key="k">
      <span class="path">{{name}}</span>
      <div class="series" v-for="marks in groups" :key="marks[0].t">
      <span v-for="(b,a) in marks" :key="a" :title="'u='+b.u+'，t='+b.t+'，'+label(k,b)" :class="{possible:label(k,b)==='未消除',got:label(k,b)==='已消除'}">{{k===3||b.u>=b.t?'·':hit&&b.t===100?'✓':'○'}}</span>
      </div>
     </template>
    </div>
    <small>✓ 已消除　○ 有保证却未消除　· 没有保证</small>
    <div class="result" aria-live="polite"><b>消除 {{hit?9:0}} / 27。</b>
     {{!expanded?'从 StaticBounds 读取上界，切换最小值规则不影响这些函数。':rule?'已能由最小值恢复上界。左右两组阈值仍未处理。':'上界接口随展开消失，又没有启用最小值规则。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';
.blocks {display:grid;grid-template-columns:3.2rem repeat(3,minmax(0,1fr));align-items:center;gap:.45rem;text-align:center;margin:.85rem 0}
.blocks strong,.path {font-size:.84rem}
.path {text-align:left}
.series {display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:1px;background:var(--rule);border:1px solid var(--rule);border-radius:5px;overflow:hidden}
.series span {background:var(--vp-c-bg);color:var(--vp-c-text-2);line-height:1.9;font-size:.9rem}
.series .possible {background:var(--vp-c-brand-soft);color:var(--tone)}
.series .got {background:var(--tone);color:var(--vp-c-bg);font-weight:600}
@media(max-width:440px){.blocks {grid-template-columns:2.7rem repeat(3,minmax(0,1fr));gap:.32rem}.blocks strong,.path {font-size:.73rem}}
</style>
