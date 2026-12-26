<script setup lang="ts">
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
type P = [number,number]
const cases:P[][]=[[[8,1],[4,4]],[[8,1],[4,4],[8,4]],[[9,1],[5,5]]]
const test=ref(0),mode=ref(0)
const data=computed(()=>{
  const pts=cases[test.value], n0=pts[1][0], n1=pts[0][0], p1=pts[1][1]
  const out=[]
  for(let p=p1;p>0;p--) for(let n=n0;n<=n1;n++) {
    const input=pts.findIndex(t=>t[0]===n&&t[1]===p)
    const cross=(p-1)*(n1-n0)-(n1-n)*(p1-1)
    const inside=[true,(p===1||p===p1)&&(n===n0||n===n1),test.value===1?cross>=0:cross===0,input!==-1][mode.value]
    out.push({n,p,inside,input,ok:p===1||n===p})
  }
  return out
})
const selected=ref<P>([8,4])
const pick=computed(()=>data.value.find(t=>t.n===selected.value[0]&&t.p===selected.value[1])!)
function change(i:number) {test.value=i;selected.value=i===2?[7,3]:[8,4]}
</script>
<template>
  <StudyFigure label="偏置长度 P 与矩阵宽度 N 的整数格点">
    <div class="controls"><button v-for="(v,i) in ['甲','乙','丙']" :key="v" @click="change(i)" :aria-pressed="test===i">{{v}}</button></div>
    <div class="controls"><button v-for="(m,i) in ['区间','逐列集合','凸包','原始点']" :key="m" @click="mode=i" :aria-pressed="mode===i">{{m}}</button></div>
    <div class="sheet">
      <div class="matrix">
        <b>P＼N</b><b v-for="pt in data.slice(0,5)" :key="pt.n">{{pt.n}}</b>
        <template v-for="(t,i) in data" :key="i">
          <b v-if="i%5===0">{{t.p}}</b>
          <button :aria-label="'N='+t.n+' P='+t.p" :aria-pressed="t===pick" :class="{included:t.inside,wrong:t.inside&&!t.ok}" @click="selected=[t.n,t.p]">{{t.input!==-1?'s'+t.input:!t.inside?'·':t.ok?'✓':'×'}}</button>
        </template>
      </div>
      <div class="hint">s 后的数是实际输入。其他格子中，✓ 合法，× 违规，· 在集合外。</div>
    </div>
    <div class="hint" aria-live="polite">共 {{data.filter(t=>t.inside).length}} 对，违规 {{data.filter(t=>t.inside&&!t.ok).length}} 对。<br>
      <strong>({{pick.n}}, {{pick.p}})</strong> {{pick.ok?'满足':'违反'}}广播条件，{{pick.input!==-1?'输入 '+pick.input+' 可达。':pick.inside?'由概括引入。':'已被排除。'}}
    </div>
  </StudyFigure>
</template>
<style scoped>
.matrix{display:grid;grid-template-columns:1.2fr repeat(5,1fr);gap:4px;text-align:center;align-items:center;max-width:400px;margin:auto;font-size:14px}
.matrix button{padding:4px 0;min-height:34px}
.matrix button.included{background:var(--wash);color:var(--ink)}
.matrix button.wrong{color:var(--accent);background:var(--vp-c-warning-soft)}
.matrix button[aria-pressed=true]{outline:2px solid var(--ink)}
</style>
