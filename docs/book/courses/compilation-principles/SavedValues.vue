<script setup>
import { computed, ref } from 'vue'
import Panel from './StorageFigure.vue'

const size = {a:4,b:1,c:6,d:1,e:1}
const variants = [
  ['保留 a', ['a','ab','abc','acd','ade'], 'abcde'],
  ['算完 c 就重算', ['a','ab','bc','ac','acd','ade'], 'abcade'],
  ['算完 d 再重算', ['a','ab','bc','cd','ad','ade'], 'abcdae']
]
const plan = ref(2)
const budget = ref(7)
const steps = computed(() => variants[plan.value][1].map((live,i) => {
  const cells = Array.from(live).flatMap(v => Array(size[v]).fill(v))
  return {op: variants[plan.value][2][i],cells}
}))
const peak = computed(() => Math.max(...steps.value.map(s=>s.cells.length)))
</script>

<template>
  <Panel>
    <strong>分配输出后，释放输入前</strong>
    <div class="controls" role="group" aria-label="保存或重算">
      <button v-for="([name],i) in variants" :key="name" :aria-pressed="plan===i" @click="plan=i">{{name}}</button>
    </div>
    <label>预算 {{budget}} 格<input type="range" min="6" max="11" v-model.number="budget" /></label>
    <div v-for="({op,cells},i) in steps" :key="i" class="allocation">
      <b>算 {{op}}</b>
      <span v-for="k in 11" :key="k" :class="{fresh:cells[k-1]===op, over:k>budget&&k<=cells.length}">{{cells[k-1]}}</span>
      <b :class="{warning:cells.length>budget}">{{cells.length}}</b>
    </div>
    <div class="note" aria-live="polite">{{steps.length}} 次求值，峰值 {{peak}} 格。
      <span v-if="peak>budget" class="warning">第 {{steps.findIndex(s=>s.cells.length>budget)+1}} 步首次超出预算。</span>
      <span v-else>全程符合预算。</span>
    </div>
    <figcaption>每行只数同时存在的格子，横向位置不代表地址。粗体字母是新输出，斜纹表示超额。</figcaption>
  </Panel>
</template>
<style scoped>
.allocation{display:grid;grid-template-columns:2.7em repeat(11,1fr) 1.6em;align-items:center;text-align:center;gap:2px;margin:5px 0}
.allocation span{border-radius:3px;min-height:1.9em;line-height:1.9em;background:var(--paper)}
.allocation span:empty{background:transparent;outline:1px dashed var(--rule)}
.allocation .fresh{font-weight:800;background:var(--soft);color:var(--accent)}
.allocation .over{color:var(--warn);background-image:repeating-linear-gradient(135deg,transparent 0 4px,var(--vp-c-warning-soft) 4px 7px);outline:1px solid var(--warn)}
</style>
