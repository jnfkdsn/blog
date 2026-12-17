<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
import five from '../../../../../examples/inference-systems/results/5pages.json'
import six from '../../../../../examples/inference-systems/results/6pages.json'
const capacity=ref(5), step=ref(2)
const steps=computed(()=>capacity.value===5?five:six)
const event=computed(()=>steps.value[step.value])
function setCap(n){capacity.value=n;step.value=Math.min(step.value,steps.value.length-1)}
const slots=computed(()=>{
  const cells=Array.from({length:capacity.value},()=>['·','·'])
  for(let j=0;j<=step.value;j++){
    for(const [n,pos,token,p,k] of steps.value[j].rows){
      if(k===0) cells[p]=['·','·']
      cells[p][k]=n+pos
    }
  }
  // Stale bytes in returned pages are not part of any current history.
  const owned=new Set(Object.values(event.value.blocks).flat())
  return cells.map((pair,p)=>owned.has(p)?pair:['·','·'])
})
function owner(row){
  const e=event.value.emit.find(x=>x[0]===row)
  return e ? e[1]+' 第 '+e[2]+' 项为 '+e[3] : '无新输出'
}
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="n in [5,6]" :key="n" :aria-pressed="capacity===n" @click="setCap(n)">{{n}} 页</button>
      </div>
      <div class="opts">
        <button v-for="(_,i) in steps" :key="i" :aria-pressed="step===i" @click="step=i">第 {{i+1}} 轮</button>
      </div>
      <div class="line"><strong>时刻 {{event.start}} → {{event.end}}</strong><output aria-live="polite">{{event.evict.length?'抢占 '+event.evict.join('、'):'无抢占'}}，计算 {{event.rows.length}} 行</output></div>
      <div class="rack">
        <div v-for="(pair,i) in slots" :key="i">
          <small>页 {{i}}</small>
          <span v-for="(x,k) in pair" :key="k" :class="{hot:event.rows.some(r=>r[3]===i&&r[4]===k)}">{{x}}</span>
        </div>
      </div>
      <div class="note">图示执行写完、尚未释放的有效位置。A3 表示 A 的位置 3，实线框标出本轮新写入的槽。旧页归还后就不再显示原内容。</div>
      <div class="mapping" v-for="([n,pos,t,p,k],row) in event.rows" :key="row">
        <span>行 {{row}} · {{n}}{{pos}} 输入 {{t}}</span>
        <span>页 {{p}} 槽 {{k}}</span>
        <strong>{{owner(row)}}</strong>
      </div>
      <div class="note">轮末退出 {{event.exit.join('、')||'无'}}　空闲页 {{event.free.join('、')||'无'}}</div>
    </div>
    <figcaption>两份记录使用同样的提示、停止条件和行数上限。切换容量，检查第三轮页 3 的写入者与 C 的交付时刻。</figcaption>
  </figure>
</template>
<style scoped>
.rack{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:4px;text-align:center;margin:14px 0}
.rack span{display:block;background:var(--vp-c-bg);border:1px dashed var(--vp-c-divider);border-radius:4px;margin-top:4px;padding:3px 0}
.rack .hot{border:1px solid var(--vp-c-brand-2);color:var(--vp-c-brand-1);font-weight:bold;background:var(--vp-c-brand-soft)}
.mapping{display:grid;grid-template-columns:1.3fr 1fr 1fr;gap:6px;padding:7px 0;border-bottom:1px solid var(--vp-c-divider)}
@media(max-width:560px){.mapping{grid-template-columns:1fr auto}.mapping strong{grid-column:1/-1}}
</style>
