<script setup>
import { ref, computed } from 'vue'
import '../gpu/panels.css'

const b = ref(961), part = ref(2)
const runs = computed(()=>{
  const pages = [3, Math.ceil(b.value/64), 4]
  const price = Math.ceil((pages.reduce((a,c)=>a+c,0)+15)/4)+5
  const counts = [0,0,0], rows = []
  let i=0,start=0
  for(let k=0;k<4;k++){
    let left = price, row=[]
    while(i<3 && left>5){
      const end=Math.min(pages[i],start+left-5)
      row.push({i,name:'ABC'[i],start,end,j:counts[i]++})
      left-=5+end-start
      start=end
      if(end===pages[i]) {i++;start=0}
    }
    rows.push(row)
  }
  const ptr=[0,counts[0],counts[0]+counts[1],counts.reduce((a,c)=>a+c,0)]
  return {rows,ptr,counts,price}
})
</script>
<template>
<figure class="ker partitions">
<div class="panel">
  <div class="top">三条请求，四个分区<span class="label">每分区预算 {{runs.price}}</span></div>
  <div class="options">
    <button v-for="n in [961,897,513]" :key="n" :aria-pressed="b===n" @click="b=n">B 长 {{n}}</button>
  </div>
  <div class="label">选中一行查看分段。灰格代表固定代价，每个字母代表一页。</div>
  <button v-for="(row,k) in runs.rows" :key="k" class="lane" :aria-pressed="part===k" @click="part=k">
    <b>{{k}}</b>
    <span class="cells" :style="{gridTemplateColumns:'repeat('+runs.price+',1fr)'}">
      <template v-for="s of row" :key="s.i">
        <i class="fee">5</i>
        <i v-for="j in s.end-s.start" :key="j" :class="s.name">{{s.name}}</i>
      </template>
    </span>
  </button>
  <div class="answer" aria-live="polite">
    <b>分区 {{part}}</b>
    <div v-for="s in runs.rows[part]" :key="s.i">{{s.name}} 的页 [{{s.start}}, {{s.end}}) · {{runs.counts[s.i]===1?'直接写回':'暂存槽 '+(runs.ptr[s.i]+s.j)}}</div>
    <div v-if="runs.rows[part].length===0">无任务</div>
  </div>
  <div class="note">段数前缀和 [{{runs.ptr.join(', ')}}]</div>
</div>
<figcaption>保持 A 长 129，C 长 193。比较 B 长 961 和 897，观察分区 2 中的 C 从哪一页开始、到哪一页结束。</figcaption>
</figure>
</template>
<style scoped>
.ker .lane{display:flex;align-items:center;width:100%;border:1px solid transparent;border-radius:6px;padding:5px;margin-top:4px;gap:6px;font-size:13px}
.ker .lane[aria-pressed=true]{border-color:var(--ac)}
.cells{display:grid;gap:2px;flex:1;background:var(--vp-c-bg-soft);border-radius:3px}
.cells i{font-size:12px;font-style:normal;line-height:26px;border-radius:3px}
.fee{grid-column:span 5;background:var(--vp-c-default-soft)}
.A{background:var(--warm);color:var(--amber)}
.B{background:var(--tile);color:var(--ac)}
.C{background:var(--vp-c-tip-soft,#8472cb26)}
</style>
