<script setup>
import {computed,ref} from 'vue'
import './panels.css'
const w=ref(4),n=ref(289),reserve=ref(false)
const per=computed(()=>reserve.value?5:w.value===4?12:24)
const p=computed(()=>24*per.value)
const rounds=computed(()=>Math.ceil(n.value/p.value))
const left=computed(()=>(n.value-1)%p.value+1)
const pct=x=>(100*x).toFixed(1)+'%'
</script>
<template>
 <figure class="ker occ"><div class="panel">
  <div class="top">24 个 SM 的最后一波 <span class="label">一次启动 · 等时任务模型</span></div>
  <div class="options">
   <button v-for="k in [1,4]" :key="k" :aria-pressed="w===k" @click="w=k">{{k}} 束 / 块</button>
   <button :aria-pressed="reserve" @click="reserve=!reserve">额外留 16 KiB</button>
  </div>
  <label class="line">行数<input type="range" min="1" max="1153" v-model.number="n"/><b class="num">{{n}}</b></label>
  <div class="options"><button @click="n=8">仅 8 行</button><button @click="n=p">刚好一波</button><button @click="n=p+1">多一行</button></div>
  <div class="metrics"><span>每 SM 最多<b>{{per}} 块</b></span><span>一波最多<b>{{p}} 块</b></span><span>所需轮数<b>{{rounds}}</b></span></div>
  <div class="line"><span>最后一波</span><b>{{left}} / {{p}}</b></div>
  <div class="devices" aria-hidden="true">
   <div v-for="sm in 24" :key="sm"><i v-for="j in per" :key="j" :class="{use:(j-1)*24+sm<=left}"></i></div>
  </div>
  <div class="answer" aria-live="polite">理论占用率 {{pct(per*w/48)}}。在 {{rounds}} 轮的 {{p*rounds}} 个位置上，总共安排了 {{n}} 个块，利用比例为 {{pct(n/(p*rounds))}}。</div>
 </div><figcaption>一列表示一个 SM，一格容纳一个块。以轮流分配为例，只画最后一波。实际调度无须遵循此顺序。额外预留的配置来自占用率查询。</figcaption></figure>
</template>
<style scoped>
.devices{display:grid;grid-template-columns:repeat(24,minmax(0,1fr));gap:3px}
.devices div{display:flex;flex-direction:column-reverse;gap:2px}
.devices i{background:var(--vp-c-bg-soft);border:1px solid var(--edge);height:8px;border-radius:2px}
.devices i.use{background:var(--ac);border-color:var(--ac)}
</style>
