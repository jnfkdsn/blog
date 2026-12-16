<script setup>
defineProps({ focus: String, region: Array, boundary: Array, labels: Object, witness: Array, tree: Boolean, alt: String })
const nodes = [['A',151,25],['B1',151,100],['B2',151,178],['B3',281,100],['B4',244,260],['B5',56,260]]
const common = [
  ['A','B1','M151 47V74'], ['B1','B2','M151 122V152'], ['B1','B3','M195 100H234'],
  ['B2','B4','M178 200L217 234'], ['B2','B5','M124 200L83 234']
]
const extra = [['B5','B1','M56 238V112Q56 100 68 100H103'], ['B4','B3','M260 238L281 126']]
</script>

<template>
  <svg viewBox="0 0 330 288" role="img" :aria-label="alt">
    <defs>
      <marker v-for="i in ['line','hit']" :key="i" :id="(tree ? 'tree-' : 'mark-')+i"
              viewBox="0 0 10 10" markerWidth="5" markerHeight="5" refX="8" refY="5" orient="auto">
        <path d="M0 0L10 5L0 10Z" :fill="i === 'line' ? 'var(--vp-c-text-2)' : 'var(--vp-c-brand-1)'"/>
      </marker>
    </defs>
    <path v-for="[p,q,d] in (tree ? common : common.concat(extra))" :key="p+q" :d="d"
          fill="none" :stroke="witness?.includes(p+q) ? 'var(--vp-c-brand-1)' : 'var(--vp-c-text-2)'"
          :stroke-width="witness?.includes(p+q) ? 3.5 : 1.8"
          :marker-end="'url(#'+(tree ? 'tree-' : 'mark-')+(witness?.includes(p+q) ? 'hit' : 'line')+')'"/>
    <g v-for="[b,x,y] in nodes" :key="b" :transform="'translate('+x+' '+y+')'"
       :class="{inside:region?.includes(b),active:focus === b}">
      <rect x="-43" y="-21" width="86" height="42" rx="8"/>
      <rect v-if="boundary?.includes(b)" x="-39" y="-17" width="78" height="34" rx="6" class="rim"/>
      <text :y="labels ? -3 : 6">{{ b }}</text>
      <text v-if="labels" y="15" class="data">{{ labels[b] }}</text>
    </g>
  </svg>
</template>

<style scoped>
svg{display:block;width:100%;max-width:346px;margin:auto}
rect{fill:var(--vp-c-bg);stroke:var(--vp-c-divider);stroke-width:1.6}
.inside rect,.active rect{fill:var(--vp-c-brand-soft);stroke:var(--vp-c-brand-1)}
.active rect{stroke-width:3}
rect.rim,.inside rect.rim,.active rect.rim{stroke:var(--vp-c-warning-1);stroke-width:2;fill:none;stroke-dasharray:5 3}
text{fill:var(--vp-c-text-1);font:600 17px var(--vp-font-family-mono);text-anchor:middle}
text.data{font:16px var(--vp-font-family-base)}
.active text{fill:var(--vp-c-brand-1);font-weight:700}
</style>
