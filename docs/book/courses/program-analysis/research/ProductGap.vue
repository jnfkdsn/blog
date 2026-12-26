<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {computed, ref} from "vue"

const cases = [
  {factors:"0011 × 0?10", parts:"??10"},
  {factors:"000? × 1111", parts:"????"},
  {factors:"1?1? × 11?1", parts:"????"}
]
const selected=ref(0)
const mode=ref(0)
const modes=["部分积与区间","最佳已知位","具体乘积"]
const current=computed(()=>cases[selected.value])
const domain=Array.from({length:16},(_,i)=>i)
const binary=(n:number)=>n.toString(2).padStart(4,"0")
function expand(pattern:string){
  return domain.filter(n=>[...pattern].every((x,i)=>x==="?" || binary(n)[i]===x))
}
const actual=computed(()=>{
  const [xs,ys]=current.value.factors.split(" × ").map(expand)
  return new Set(xs.flatMap(x=>ys.map(y=>x*y%16)))
})
const best=computed(()=>[0,1,2,3].map(i=>{
  const bits=new Set([...actual.value].map(n=>binary(n)[i]))
  return bits.size===1?[...bits][0]:"?"
}).join(""))
const pattern=computed(()=>[current.value.parts,best.value,""][mode.value])
const included=computed(()=>pattern.value?new Set(expand(pattern.value)):actual.value)
const rejected=(n:number)=>included.value.has(n) && (n+1)%16>=8
const failures=computed(()=>domain.filter(rejected))
</script>
<template>
  <StudyFigure label="乘积表示与加一后的上界检查">
    <div class="controls mono" role="group" aria-label="输入模式">
      <button v-for="(c,i) in cases" :key="c.factors" :aria-pressed="selected===i" @click="selected=i">{{c.factors}}</button>
    </div>
    <div class="controls" role="group" aria-label="传给加法的乘积">
      <button v-for="(m,i) in modes" :key="m" :aria-pressed="mode===i" @click="mode=i">{{m}}</button>
    </div>
    <div>传给加法的值 <b class="mono">{{pattern || "精确集合"}}</b> · 共 {{included.size}} 个</div>
    <div class="hint">每格上行是乘积，下行是加一后模 16 的结果。横线表示已排除。</div>
    <div class="grid">
      <div v-for="n in domain" :key="n" class="cell" :class="{active:actual.has(n),bad:rejected(n)}">
        <span>{{n}}</span>
        <b>{{included.has(n)?(n+1)%16:"—"}}</b>
        <small>{{actual.has(n)?"实":rejected(n)?"拒":included.has(n)?"补":""}}</small>
      </div>
    </div>
    <div aria-live="polite" class="value">
      <template v-if="failures.length">额外允许的乘积 {{failures.join("、")}} 会使检查失败，必须保留检查。</template>
      <template v-else>加一后都小于 8，可以删除检查。</template>
    </div>
    <div class="hint">“实”表示实际乘积。额外引入的值中，“补”会通过检查，“拒”会触发拒绝。</div>
  </StudyFigure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:repeat(8,1fr);gap:4px;margin:12px 0}.cell{text-align:center;border:1px solid var(--line);background:var(--vp-c-bg);border-radius:6px;line-height:1.5;display:grid;padding:3px 0}
.cell b{border-top:1px solid var(--line)}.cell small{height:1.4em}.cell.bad{border-color:var(--accent);color:var(--accent)}
</style>
