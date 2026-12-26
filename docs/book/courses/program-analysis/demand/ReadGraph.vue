<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const mode=ref(1)
const cursor=ref(2)
const names=['E','A','B','H','K','L','Q']
const xy=[[104,20],[46,78],[162,78],[104,139],[192,139],[192,204],[32,204]]
const visit=['Q','H','A','B','L','K']
const open=(node:string)=>visit.indexOf(node)>=0 && visit.indexOf(node)<cursor.value
const arcs=[
 ['E','A','M94 33 L60 64'],['E','B','M114 33 L148 64'],
 ['A','H','M57 90 L90 125'],['B','H','M151 90 L118 125'],
 ['H','K','M120 139 H172'],['K','L','M192 155 V184'],
 ['L','H','M176 204 Q104 204 104 159'],['H','Q','M92 150 L47 191']
]
const depends=(v:string)=>v!=='A' && v!=='B' && !(v==='K' && mode.value===2)
const hint=computed(()=>[
 'Q 先请求 H。此处还没有任何写者答案。',
 'H 要查 A、B 和回边上的 L。',
 'A 的写覆盖整格，不必请求 E。',
 'B 同样截断了对 E 的依赖。',
 'L 把问题交给 K。',
 mode.value===2 ? 'K 必写，依赖在这里停止。控制仍然可以循环。' : 'K 再次读到 H 的方程。已经发现它，就不再重复展开。'
][cursor.value-1])
</script>
<template>
  <StudyFigure label="从 Q 逆着数据依赖找方程">
    <div class="controls">
      <button v-for="(s,i) in ['K 不写','K 可能写','K 必写']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button>
    </div>
    <div class="sheet">
      <svg viewBox="0 0 226 230" role="img" aria-label="从入口 E 经 A 或 B 到达 H。H 可到 Q，也可经 K 和 L 循环。">
        <defs>
          <marker v-for="i in [0,1]" :id="'rr'+i" :key="i" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" :fill="i?'var(--ink)':'var(--muted)'"/></marker>
        </defs>
        <path v-for="([u,v,d]) in arcs" :key="u+v" :d="d" class="arc" :class="{skip:!depends(v),used:depends(v)&&open(v)}" :marker-end="'url(#rr'+(depends(v)&&open(v)?1:0)+')'"/>
        <g v-for="(s,i) in names" :key="s" :transform="'translate('+xy[i]+')'" :class="{seen:open(s),here:s===visit[cursor-1]}">
          <circle r="16"/><text y="5">{{s}}</text>
        </g>
      </svg>
      <div class="mono">已展开　{{visit.slice(0,cursor).join(' · ')}}</div>
    </div>
    <div class="hint">箭头从输入指向使用者。虚线只有控制流，着色实线是已查的依赖。</div>
    <div class="controls">
      <button :disabled="cursor===1" @click="cursor--">退一步</button>
      <button :disabled="cursor===6" @click="cursor++">展开下一行</button>
      <button @click="cursor=6">全部展开</button>
    </div>
    <div aria-live="polite">{{hint}}</div>
  </StudyFigure>
</template>
<style scoped>
svg{display:block;max-width:278px;width:100%;margin:0 auto 4px}
.arc{stroke:var(--muted);fill:none;stroke-width:1.3}
.skip{stroke-dasharray:4 4}.used{stroke:var(--ink);stroke-width:2}
circle{fill:var(--vp-c-bg);stroke:var(--line);stroke-width:1.5}
text{font:600 14px var(--vp-font-family-mono);text-anchor:middle;fill:var(--muted)}
.seen circle{fill:var(--wash);stroke:var(--ink)}.seen text{fill:var(--ink)}
.here circle{fill:var(--ink)}.here text{fill:var(--vp-c-bg)}
</style>
