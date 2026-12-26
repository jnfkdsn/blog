<script setup lang="ts">
import { ref,computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const mode=ref(0)
const steps=[
  {name:'真分支',l:0,u:9,extra:'留下 0、4、8。加四后最大的数是 12。'},
  {name:'回到循环头',l:0,u:12,extra:'端点已经符合余数，区间不动。中间的空隙仍要靠同余表示。'},
  {name:'假分支',l:10,u:12,extra:'只剩 12。同余分量也可以收紧为单点。'},
  {name:'另加条件',l:5,u:7,extra:'找不到 4 的倍数，两个分量一起变成底。'}
]
const s=computed(()=>steps[mode.value])
const points=Array.from({length:13},(_,i)=>i)
const valid=computed(()=>points.filter(x=>x>=s.value.l&&x<=s.value.u&&x%4===0))
const bounds=computed(()=>valid.value.length?[valid.value[0],valid.value[valid.value.length-1]]:[1,0])
</script>
<template>
  <StudyFigure label="约化改变了区间，哪些整数仍被两边共同接受？">
    <div class="controls"><button v-for="(v,i) in steps" :key="v.name" :aria-pressed="mode===i" @click="mode=i">{{v.name}}</button></div>
    <div class="sheet">
      <div v-for="(range,k) in [[s.l,s.u],bounds]" :key="k">
        <div class="name">{{k===0?'原区间':'约化后'}} {{range[0]>range[1]?'空集':'['+range.join(', ')+']'}}</div>
        <div class="dots"><span v-for="x in points" :key="x" :class="{inside:x>=range[0] && x<=range[1],yes:valid.includes(x)}">{{x}}</span></div>
      </div>
      <div class="hint">底色标出区间。带圈的数还满足模 4 余 0。</div>
    </div>
    <div class="hint" aria-live="polite">{{s.extra}}</div>
  </StudyFigure>
</template>
<style scoped>
.name{margin:5px 0}
.dots{display:grid;grid-template-columns:repeat(13,1fr);text-align:center;color:var(--muted);padding-bottom:8px;font-size:clamp(12px,3vw,15px)}
.inside{background:var(--wash);color:var(--vp-c-text-1)}
.yes{outline:1px solid var(--ink);color:var(--ink);font-weight:bold;border-radius:50%}
</style>
