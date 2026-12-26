<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {ref,computed} from 'vue'
const shift=ref(false), row=ref(0), stride=ref(20),mask=ref('1111')
const n=computed(()=>mask.value==='1110'?19:20)
const groups=computed(()=>[16,18].map((x,i)=>{
  const p=(shift.value?4:0)+4*(row.value*stride.value+x)
  const m=mask.value.slice(2*i,2*i+2)
  const tests=[p%8===0,x+2<=n.value,m==='11']
  return {x,p,m,tests,out:m==='00'?'不访问':tests.every(Boolean)?'允许宽读':'按有效位逐项读'}
}))
</script>
<template>
  <StudyFigure label="两个相邻元素可以一起读吗">
    <div class="controls">
      <button :aria-pressed="shift" @click="shift=!shift">基址偏 4 字节</button>
      <button :aria-pressed="row===1" @click="row=1-row">换到第 1 行</button>
      <button :aria-pressed="stride===21" @click="stride=41-stride">步长改为 21</button>
    </div>
    <div class="controls">
      <span>掩码</span>
      <button v-for="m in ['1111','1110','1101','1100']" :key="m" :aria-pressed="mask===m" @click="mask=m">{{m}}</button>
    </div>
    <div aria-live="polite">
      <div>基址 {{shift?4:0}}，第 {{row}} 行，步长 {{stride}}，行长 {{n}}。</div>
      <div class="pair">
        <div v-for="g in groups" :key="g.x" class="sheet">
          <b>{{g.x}}、{{g.x+1}}</b>　掩码 {{g.m}}
          <div>地址 {{g.p}}</div>
          <div v-for="(ok,i) in g.tests" :key="i" :class="{value:ok}">{{['对齐','界内','全开'][i]}}　{{ok?'是':'否'}}</div>
          <strong>{{g.out}}</strong>
        </div>
      </div>
    </div>
    <div class="hint">1110 模拟末尾不足一组的行，行长随之改为 19。另三种掩码的行长都是 20。</div>
  </StudyFigure>
</template>
<style scoped>
.pair{display:grid;grid-template-columns:1fr 1fr;gap:5px;text-align:center;margin-top:8px}.pair .sheet{padding:8px 2px}.pair strong{border-top:1px solid var(--line);padding-top:5px;display:block}
</style>
