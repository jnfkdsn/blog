<script setup lang="ts">
import { ref,computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const choices=[
  {a:'????',b:'??1?',x:1},
  {a:'??00',b:'??10',x:4},
  {a:'????',b:'0010',x:5}
]
const pick=ref(0)
const guard=ref(0)
const item=computed(()=>choices[pick.value])
function words(pattern:string){
  return Array.from({length:16},(_,i)=>i).filter(i=>Array.from(pattern).every((c,j)=>c==='?'||Number(c)===((i>>(3-j))&1)))
}
const ys=computed(()=>words(item.value.b))
const mask=computed(()=>15 >> (item.value.a.match(/0*$/)?.[0].length || 0))
const accept=computed(()=>{
  const a=ys.value[0], b=ys.value[ys.value.length-1]
  return [a===2,a===2&&b===2,(a&mask.value)===(2&mask.value)&&(b&mask.value)===(2&mask.value)][guard.value]
})
const out=computed(()=>accept.value?item.value.a.slice(1)+'0':'????')
const off=computed(()=>ys.value.filter(y=>!words(out.value).includes(item.value.x*y%16)))
</script>

<template>
  <StudyFigure label="乘法能否换成左移一位">
    <div class="controls mono">
      <button v-for="(c,i) in choices" :key="i" :aria-pressed="pick===i" @click="pick=i">{{ c.a }} × {{ c.b }}</button>
    </div>
    <div class="controls">
      <button v-for="(c,i) in ['最小值为 2','固定为 2','低位同余']" :key="c" :aria-pressed="guard===i" @click="guard=i">{{ c }}</button>
    </div>
    <div aria-live="polite">
      <div class="sheet">
        <div>y 从 {{ ys[0] }} 到 {{ ys[ys.length-1] }}，同余条件用模 {{ mask+1 }}。</div>
        <b class="value">{{ accept?'允许左移':'退回未知' }}　{{ out }}</b>
      </div>
      <div class="hint">固定 x = {{ item.x }}。枚举 y，表中计算四位乘积。</div>
      <div class="products">
        <div v-for="y in ys" :key="y" class="sheet" :class="{bad:off.includes(y)}">
          y = {{ y }}<br><b class="mono">{{ (item.x*y%16).toString(2).padStart(4,'0') }}</b>
          <div>{{ off.includes(y)?'违反':'符合' }}</div>
        </div>
      </div>
      <div v-if="off.length" class="bad">找到反例　x = {{ item.x }}，y = {{ off[0] }}</div>
      <div v-else>选中的 x 没有提供反例。还要检查其他 x。</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.products{display:grid;grid-template-columns:repeat(auto-fit,minmax(62px,1fr));gap:5px;text-align:center;margin:8px 0}
.products .sheet{padding:6px 2px}
.bad{color:var(--accent);border-color:currentColor;font-weight:600}
</style>
