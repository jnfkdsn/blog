<script setup lang="ts">
import {ref,computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const modes=['原始求值','下安全','最早','最晚']
const chosen=ref(2),route=ref(0)
const routes=['经 L','经 RJ','经 K']
const desc=computed(()=>[
  ['在 L 和 U 各算一次，再到循环体 B 算两次。P 的调用输出 −1。','在 U 算一次，再到循环体 B 算两次。','K 把 x 改为 0。这条路径绕过循环，只在 W 算一次。'],
  ['P 到 L 必定使用旧 x。H 可以从 HZ 退出，所以 H 没有着色。','RJ 必经 U。R 还可以走到 K 改写 x，所以 R 没有着色。','从 K 出发会先改写 x。W 用到新 x，所以只有 W 在本次路径上着色。'],
  ['在 P 算出 9，经过调用后交给 L、U 和两次 B 使用。','在 RJ 补算 9，供 U 和两次 B 使用。','K 改写 x，不能在 R 预先算好。仍在 W 算一次。'],
  ['把 P 的计算推迟到调用后的 L。U 和两次 B 仍复用它。','仍在 RJ 补算。若等到 J 再算，左路也得重算。','新 x 只在 W 用到。W 已经是最晚的求值点。']
][chosen.value][route.value])
const points:Record<string,[number,number]>={
  A:[150,22],P:[57,74],R:[224,74],L:[57,126],RJ:[164,155],K:[259,155],
  LJ:[57,180],J:[108,221],U:[108,272],UH:[108,324],H:[108,379],B:[31,430],
  N:[31,328],NH:[31,379],HZ:[193,379],W:[259,272],WZ:[259,379],Z:[226,430]}
const links='A P,A R,P L,L LJ,LJ J,R RJ,R K,RJ J,K W,W WZ,WZ Z,J U,U UH,UH H,H HZ,H B,B N,N NH,NH H,HZ Z'.split(',')
const active=computed(()=>new Set(['L U B W','P L LJ RJ J U B W','P RJ W','L RJ W'][chosen.value].split(' ')))
const path=computed(()=>['A P L LJ J U UH H B N NH H B N NH H HZ Z','A R RJ J U UH H B N NH H B N NH H HZ Z','A R K W WZ Z'][route.value])
const visits=computed(()=>path.value.split(' ').filter(b=>active.value.has(b)))
const coords=(s:string)=>{
  const [a,b]=s.split(' ')
  const [x,y]=points[a], [x2,y2]=points[b]
  if(s==='B N')return 'M31,430 L6,430 L6,328 L31,328'
  return 'M'+x+','+y+' L'+x2+','+y2
}
</script>
<template>
<StudyFigure label="mixed 的求值点 · x = 8，n = 2">
  <div class="controls"><button v-for="(name,i) in modes" :key="name" :aria-pressed="chosen===i" @click="chosen=i">{{name}}</button></div>
  <div class="panes">
    <svg viewBox="0 0 300 456" role="img" aria-label="实色节点为所选集合，粗线为本次路径。回边从 B 经 N 和 NH 返回 H。">
      <path v-for="s in links" :key="s" :d="coords(s)" class="edge" :class="{via:(' '+path+' ').includes(' '+s+' ')}" />
      <path d="M2 367l4 -7 4 7 M27 353l4 7 4 -7 M65 375l7 4 -7 4 M69 401l-4 8 9 -2" class="arr"/>
      <g v-for="([x,y],b) in points" :key="b" :transform="'translate('+x+' '+y+')'" :class="{mark:active.has(String(b))}">
        <rect x="-21" y="-15" width="42" height="30" rx="7"/>
        <text y="5">{{b}}{{['L','B','U','W'].includes(String(b))?'*':''}}</text>
      </g>
    </svg>
    <div>
      <div class="hint">粗线表示本次路径，星号表示原有使用。<span v-if="route!==2">B 经左侧的线到 N，再经 NH 回 H。</span><span v-else>K 改写 x，随后进入 W。</span></div>
      <div class="controls"><button v-for="(r,i) in routes" :key="r" :aria-pressed="route===i" @click="route=i">{{r}}</button></div>
      <div class="sheet" aria-live="polite">
        <div>{{desc}}<div v-if="chosen===1">着色表示从该点出发的所有路径都满足下安全条件，不能据此决定插入位置。</div></div>
        <div v-if="chosen!==1" class="value">求值 {{visits.length}} 次　{{visits.join(' → ')}}</div>
        <div>调用记录　{{['−1, 9, 9, 9, 9','9, 9, 9','1'][route]}}</div>
      </div>
    </div>
  </div>
</StudyFigure>
</template>
<style scoped>
.panes{display:grid;gap:10px;align-items:center}
svg{width:100%;max-width:310px;margin:auto;display:block}
@container (min-width:540px){.panes{grid-template-columns:1.1fr 1fr}}
@container (max-width:400px){svg{max-width:265px}.panes{gap:0}.panes .hint{margin-top:6px}}
.edge,.arr{stroke:var(--muted);fill:none;stroke-width:1.35}.via{stroke-width:3.4;stroke:var(--ink)}
.arr{stroke:var(--vp-c-text-1);stroke-width:2}
rect{fill:var(--vp-c-bg);stroke:var(--muted)}
text{text-anchor:middle;fill:currentColor;font:600 14px var(--vp-font-family-mono)}
.mark rect{fill:var(--ink);stroke:var(--ink)}.mark text{fill:var(--vp-c-bg)}
.pa-view{container-type:inline-size}
</style>
