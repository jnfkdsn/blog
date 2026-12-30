<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const word=ref(0)
const seen=ref(1)
const data=[[30,18,2,29,17,4],[30,11,9,29,13,8]]
const rows=computed(()=>{let s=0;return data[word.value].map((w,i)=>({w,i})).sort((a,b)=>b.w-a.w).map(r=>({...r,total:s+=r.w,known:r.i%3<seen.value}))})
const sum=computed(()=>rows.value.filter(r=>r.known).reduce((s,r)=>s+r.w,0))
const stop=computed(()=>rows.value.findIndex(r=>r.total>=90)+1)
</script>
<template>
  <figure class="di" data-demo="NucleusBound">
<div class="choose"><button v-for="(s,i) in ['词表甲','词表乙']" :key="s" :aria-pressed="word===i" @click="word=i">{{s}}</button></div>
<div class="choose"><button v-for="n in [1,2,3]" :key="n" :aria-pressed="seen===n" @click="seen=n">每片报 {{n}} 项</button></div>
<div class="legend">按真实全局名次展开，暖色为未上报项</div>
<div v-for="(r,i) in rows" :key="r.i" class="tally">
<span :class="{bad:!r.known}">{{r.known?'已报':'未报'}} {{r.i}}</span>
<div class="bar" style="flex:1"><i :class="{extra:!r.known}" :style="{width:r.total+'%'}"/></div>
<b style="min-width:4em">{{r.total}}% {{i+1===stop?'停':''}}</b>
</div>
<div class="readout" aria-live="polite">上报质量 {{sum}}%。真实前缀需 {{stop}} 项。{{seen===1?'无法仅凭这两项确定截断点。':seen===3?'所有项都已收到。':word?'各片只剩一项，可推得 9% 和 8%。再取 9% 即可。':'余下两项仅为 2% 和 4%，均小于第四项 17%。'}}</div>
<figcaption>图中向读者揭示了完整顺序。接收者只知道已报的编号、概率和每片总量。</figcaption>
  </figure>
</template>
