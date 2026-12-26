<script setup lang="ts">
import {computed,ref} from "vue"
import StudyFigure from "../StudyFigure.vue"

// Projection of the FIFO trace of chain(). Only the seed and data-bearing
// edges are displayed. The suffixes of the triples are program points/facts.
const paths=["(Λ, start, Λ)","(Λ, A, raw)","(p, entry, p)","(p, exit, ret)","(Λ, B, u)","(Λ, done, v)"]
const steps=[
  ["初始化","从 main 的入口开始。路径边第一次加入 paths 时，同时排入工作表。"],
  ["生成 raw","沿 start 到 A 的普通边，由零事实生成 raw。入口仍是 main 的 Λ。"],
  ["A 登记前缀","记下谁在等 raw 的结果。进入 id 时从形参 p 开始一行，暂时没有能把 u 送到 B 的摘要。"],
  ["在 id 内传播","沿 entry 到 exit，把 p 送到 ret。出口路径边已经入队，尚未处理，end 还没有这一项。"],
  ["A 收到新摘要","在出口得到 p → ret。分别按 A 和 B 的返回变量换名，再接上各自的实参。A 有等待的前缀 Λ，立即把 u 送到 B。B 的摘要也已写好，但它的前缀还没有登记。"],
  ["B 查询已有摘要","现在才登记 B 的前缀。id 的入口路径边早已在 paths 里，无需再次入队。用 B 已有的 u → v，把 v 送到 done。"],
  ["记录 main 的结果","v 到达 main 的出口。工作表已经处理完毕，曾经见过的路径边仍留在 paths 中。"]
]
type Row = [number,string]
const tables:{name:string,role:string,rows:Row[]}[]=[
  {name:"paths",role:"已发现的路径边",rows:paths.map((p,i):Row=>[i,p])},
  {name:"prefixes",role:"调用前缀",rows:[[2,"[A, raw] → Λ"],[5,"[B, u] → Λ"]]},
  {name:"end",role:"过程出口",rows:[[4,"[id, p] → ret"],[6,"[main, Λ] → v"]]},
  {name:"back",role:"按返回位置换名",rows:[[4,"[A, p] → u"],[4,"[B, p] → v"]]},
  {name:"summary",role:"调用点摘要",rows:[[4,"[A, raw] → u"],[4,"[B, u] → v"]]}
]
const step=ref(0)
const visible=computed(()=>tables.map(t=>({...t,rows:t.rows.filter(([at])=>at<=step.value)})))
</script>
<template>
  <StudyFigure label="IFDS 制表 · 同一条出口关系的两次复用">
    <div class="controls" role="group" aria-label="跳转到通知">
      <button :aria-pressed="step===4" @click="step=4">A 前缀先到</button>
      <button :aria-pressed="step===5" @click="step=5">B 摘要先到</button>
    </div>
    <div class="sheet" aria-live="polite">
      <div class="value">{{step}} / 6　{{steps[step][0]}}</div>
      <div>本步出队　<span class="mono">{{paths[step-1] || "—"}}</span></div>
      <div>步末队列　<span class="mono">{{paths[step] || "空"}}</span></div>
      <div class="reason">{{steps[step][1]}}</div>
    </div>
    <div class="controls">
      <button :disabled="step===0" @click="step--">上一步</button>
      <button :disabled="step===6" @click="step++">下一步</button>
      <button @click="step=0">回到入口</button>
    </div>
    <div class="tables">
      <div v-for="table in visible" :key="table.name" class="sheet">
        <strong class="mono">{{table.name}}</strong> {{table.role}}
        <div class="rows mono">
          <span v-if="!table.rows.length">—</span>
          <span v-for="[at,row] in table.rows" :key="row" :class="{value:at===step}">{{at===step?"+ ":""}}{{row}}</span>
        </div>
      </div>
    </div>
    <div class="hint">“+” 标出本步新增的项。工作表位于上方，只显示初始边和当前事实非零的路径边。查表时产生的空行也略去。</div>
  </StudyFigure>
</template>
<style scoped>
.tables{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(215px,100%),1fr));gap:8px;font-size:14px}
.tables .sheet:first-child{grid-column:1/-1}
.reason{border-top:1px solid var(--line);margin-top:7px;padding-top:7px}
.rows{display:flex;flex-wrap:wrap;gap:2px 18px;margin-top:4px;color:var(--muted)}
.rows span{white-space:nowrap}
</style>
