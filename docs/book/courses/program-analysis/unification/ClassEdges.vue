<script setup lang="ts">
import {ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const step=ref(0)
const stages=['查找前','查找 s 的目标','再解引用一次']
const notes=[
  '从 L(s) 读一次 child，得到 T(s)。再沿两条虚线找根，T(s) 和 T(r) 都属于 T(p) 代表的类。',
  'find 把 T(s) 接到祖父 T(p)。少走一条虚线，L(s) 里保存的 child 仍是 T(s)。',
  '从根 T(p) 读 child 得到 T(a)，沿虚线又回到 T(p)。目标类指向自己，并查集的父指针仍然没有环。'
]
</script>

<template>
<StudyFigure label="同一组节点上的父指针和目标边">
  <div class="controls">
    <button v-for="(label,i) in stages" :key="label" :aria-pressed="i===step" @click="step=i">{{label}}</button>
  </div>
  <svg viewBox="0 0 312 193" role="img" :aria-label="notes[step]">
    <g class="key">
      <path d="M9 17h29" class="child"/><text x="66" y="21">child</text>
      <path d="M109 17h29" class="parent"/><text x="174" y="21">parent</text>
      <rect x="224" y="8" width="21" height="17" rx="4" class="root"/><text x="274" y="21">根</text>
    </g>
    <g :class="{dim:step===2}">
      <path class="child" d="M60 62H103m-8 -5l8 5 -8 5"/>
      <path v-if="step===0" class="parent" d="M131 80V138"/>
      <path v-if="step===0" class="head" d="M126 130l5 8 5 -8"/>
      <path v-else class="parent" d="M151 80L236 141"/>
      <path v-if="step!==0" class="head" d="M227 141l9 0 -3 -9"/>
    </g>
    <g :class="{dim:step!==0}">
      <path class="parent" d="M159 156H235"/>
      <path class="head" d="M226 151l9 5 -9 5"/>
    </g>
    <g :class="{dim:step!==2}">
      <path class="child" d="M252 138V80m-5 8l5 -8 5 8"/>
      <path class="parent" d="M276 80V138"/>
      <path class="head" d="M271 130l5 8 5 -8"/>
    </g>
    <g v-for="([name,x,y,root]) in [['L(s)',32,62,1],['T(s)',131,62,0],['T(r)',131,156,0],['T(p)',264,156,1],['T(a)',264,62,0]]"
       :key="name" :transform="'translate('+x+' '+y+')'">
      <rect x="-27" y="-16" width="54" height="32" rx="8" :class="{root}"/>
      <text y="5">{{name}}</text>
    </g>
  </svg>
  <div class="sheet" aria-live="polite">{{notes[step]}}</div>
</StudyFigure>
</template>

<style scoped>
svg{display:block;width:100%;max-width:420px;margin:8px auto}
text{fill:currentColor;text-anchor:middle;font:600 14px var(--vp-font-family-mono)}
.key text{font-size:13px}
rect{stroke:var(--muted);fill:var(--vp-c-bg)}
rect.root{stroke-width:2;stroke:var(--ink);fill:var(--wash)}
path{stroke:currentColor;fill:none;stroke-width:2;stroke-linejoin:round}
.parent{stroke-dasharray:5 4}
.child{stroke:var(--ink);stroke-width:2.5}
.dim{opacity:.42}
</style>
