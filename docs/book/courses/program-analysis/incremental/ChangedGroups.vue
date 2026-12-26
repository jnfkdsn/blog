<script setup lang="ts">
import { computed,ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'

const cases=[
  {name:'改成必写',from:'K 不写',rows:['K','L','H','Q'],work:[9,6,4],
    values:['{K}','{K}','{A,B,K}','{A,B,K}'],
    desc:'H → K 断开。K 自己给出写者，随后 L、H、Q 的输入依次改变。'},
  {name:'换成 skip',from:'K 必写',rows:['H K L','Q'],work:[8,5,5],
    values:['{A,B}','{A,B}'],
    desc:'H → K 恢复，K 的新方程把三行连回一个分量。Q 读到的 H 不再含 K。'},
  {name:'插入 X',from:'K 不写',rows:['X','H K L','Q'],work:[13,10,5],
    values:['{A}','{A,B}','{A,B}'],
    desc:'H 改读 X，环必须重算。传给 Q 的 H 与旧值相同，Q 可以保留。'},
  {name:'删除 X',from:'A → X → H',rows:['H K L','Q'],work:[8,5,4],
    values:['{A,B}','{A,B}'],
    desc:'去掉 X，H 改回读 A。虽然读入的集合相同，方程的输入列表变了。'}
]
const pick=ref(0)
const item=computed(()=>cases[pick.value])
</script>
<template>
  <StudyFigure label="一次编辑会让哪些分量重算">
    <div class="controls">
      <button v-for="(c,i) in cases" :key="c.name" :aria-pressed="pick===i" @click="pick=i">{{ c.name }}</button>
    </div>
    <div aria-live="polite">
      <div>原图　{{ item.from }}　→　{{ item.name }}</div>
      <div class="path">
        <div v-for="(row,i) in item.rows" :key="row" class="sheet step"
          :class="{active:row!=='Q'||pick<2}">
          <strong>{{ row }}</strong>
          <span class="mono">{{ item.values[i] }}</span>
          <span>{{ row==='Q'&&pick>=2?'保留':'重算' }}</span>
        </div>
      </div>
      <div>{{ item.desc }}</div>
    </div>
    <div class="bars">
      <template v-for="(name,i) in ['整图','区域','分量']" :key="name">
        <span>{{ name }}</span>
        <div><div class="bar" :style="{width:(item.work[i]/13*100)+'%'}" /></div>
        <b>{{ item.work[i] }} 次</b>
      </template>
    </div>
    <div class="hint">每个框表示新图中的一个分量。按依赖顺序排列，省去未变的 E、A、B。下方只数方程求值次数。</div>
  </StudyFigure>
</template>
<style scoped>
.path{display:flex;gap:6px;margin:14px 0;flex-wrap:wrap}
.step{display:grid;flex:1 1 64px;gap:3px;text-align:center;padding:7px;white-space:nowrap}
.bars{display:grid;grid-template-columns:auto 1fr auto;gap:4px 12px;align-items:center;margin-top:14px}
.bar{height:9px;background:var(--ink);border-radius:3px}
</style>
