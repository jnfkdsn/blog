<script setup>
const levels = [['a'], ['b','c'], ['p','d','q'], ['u','v'], ['t']]
const nodes = levels.flatMap((row,i) => row.map((label,j) => ({
  label, x: 176 + 124*(j-(row.length-1)/2), y: 30 + 79*i
})))
const groups = [
  {name:'given', lines:['a b','a c','b p','c q']},
  {name:'local', lines:['b d','c d']},
  {name:'induct', lines:['p u','d u','d v','q v','u t','v t']}
]
function line(edge) {
  const [p,q] = edge.split(' ').map(l => nodes.find(n => n.label===l))
  const dx=q.x-p.x, dy=q.y-p.y, length=Math.hypot(dx,dy)
  return {x1:p.x+21*dx/length, y1:p.y+21*dy/length,
          x2:q.x-25*dx/length, y2:q.y-25*dy/length}
}
</script>

<template>
  <figure class="newman">
    <svg viewBox="0 0 352 378" role="img" aria-label="从 a 分叉到 b 和 c，局部合流得到 d。以 b 为起点汇合 p、d 到 u，以 c 为起点汇合 d、q 到 v，再以 d 为起点汇合 u、v 到 t。">
      <g v-for="group in groups" :key="group.name" :class="group.name">
        <defs>
          <marker :id="'newman-'+group.name" markerWidth="6" markerHeight="6" refX="4.8" refY="3" orient="auto">
            <path d="M0 0 L5 3 L0 6 Z" fill="currentColor" />
          </marker>
        </defs>
        <line v-for="edge in group.lines" :key="edge" v-bind="line(edge)" stroke="currentColor" stroke-width="2"
          :stroke-dasharray="edge.startsWith('a') ? 'none' : '5 4'" :marker-end="'url(#newman-'+group.name+')'" />
      </g>
      <g v-for="n in nodes" :key="n.label" :transform="'translate('+n.x+','+n.y+')'"
         :class="n.label==='d'?'local':'uvt'.includes(n.label)?'induct':'given'">
        <circle r="18" fill="var(--vp-c-bg)" stroke="currentColor" stroke-width="1.5" />
        <text y="7" text-anchor="middle" font-size="22" fill="currentColor">{{ n.label }}</text>
      </g>
      <g class="induct" text-anchor="middle" font-size="18" fill="currentColor" font-weight="600">
        <text x="76" y="274">①</text><text x="276" y="274">②</text><text x="217" y="352">③</text>
      </g>
    </svg>
    <figcaption>
      实线是一步，虚线是零步或多步。<span class="local">局部合流给出 d</span>。
      <span class="induct">三次归纳依次给出 ① u、② v、③ t</span>。图中的不同字母也可以代表同一个点。
    </figcaption>
  </figure>
</template>

<style scoped>
.newman { margin: 1.5rem 0; padding: .75rem; background: var(--vp-c-bg-soft); border-radius: .9rem }
svg { display: block; width: 100%; max-width: 23rem; margin: auto; font-family: var(--vp-font-family-base) }
.given { color: var(--vp-c-text-1) }
.local { color: var(--vp-c-warning-1); font-weight: 600 }
.induct { color: var(--vp-c-brand-1); font-weight: 600 }
figcaption { max-width: 28rem; margin: .4rem auto; line-height: 1.65; font-size: .93rem }
</style>
