<script setup>
import { computed, ref } from 'vue'
const mode=ref(2), step=ref(6)
const modes=[[1,3,false],[2,6,false],[2,3,false],[2,3,true]]
function scan(h,w,right,limit=24){
  const arr=Array.from({length:35},(_,p)=>100*Math.floor(p/7)+p%7), seen=new Set()
  let last=-1, source=-1, old=0, early=false
  for(let r=1;r<5;r+=h)for(let b=0;b<6;b+=w){
    const c=right?6-w-b:b
    for(let i=r;i<r+h;i++)for(let j=c;j<c+w;j++){
      if(seen.size>=limit) break
      last=i*7+j
      source=last-6
      old=arr[source]
      early=i>1&&j<5&&!seen.has(source)
      arr[last]=old+1
      seen.add(last)
    }
  }
  return {arr,seen,last,source,old,early}
}
const row=scan(1,3,false)
const run=computed(()=>scan(...modes[mode.value],step.value))
const errors=computed(()=>[...run.value.seen].filter(p=>run.value.arr[p]!==row.arr[p]))
const pos=p=>'('+Math.floor(p/7)+','+p%7+')'
</script>

<template>
  <section class="bench" aria-label="按执行顺序回放更新">
    <strong>按执行顺序回放更新</strong>
    <div class="bar"><button v-for="([h,w,right],i) in modes" :key="i" :aria-pressed="i===mode" @click="mode=i">{{h}}×{{w}} {{right?'先右':'先左'}}</button></div>
    <div class="bar"><label>写入 {{step}} / 24 <input type="range" v-model.number="step" min="0" max="24"></label>
      <button @click="step=6">第六次</button><button @click="step=24">到结束</button></div>
    <div class="gridbox" style="--cols:7">
      <span v-for="(v,p) in run.arr" :key="p" :class="{pick:p===run.last,from:p===run.source,warn:errors.includes(p),muted:!run.seen.has(p)&&p!==run.source}">{{v}}</span>
    </div><small>下划线标出刚读的来源，虚线表示已写入且与按行参考不同。灰字尚未改写。</small>
    <div class="result" aria-live="polite"><template v-if="step">读 {{pos(run.source)}} 的 {{run.old}}，写 {{pos(run.last)}} 为 {{run.old+1}}。{{run.early?'所需的写还没有执行。':''}}</template> 已写区域有 {{errors.length}} 格不同。</div>
  </section>
</template>

<style scoped>
@import './board.css';
.gridbox{gap:2px}.gridbox span{font-size:clamp(.7rem,3vw,.89rem);min-height:2rem}
.from{text-decoration:underline 3px var(--tone);text-underline-offset:4px}
.pick{outline:2px solid var(--tone);outline-offset:-2px}
</style>
