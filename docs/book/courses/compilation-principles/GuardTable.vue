<script setup>
import {computed,ref} from 'vue'
import Panel from './StorageFigure.vue'
const pick = ref(0)
const versions=[
  {name:'单列',guard:'N = 1', accepts:n=>n===1, safe:n=>n===1},
  {name:'宽行',guard:'总是通过', accepts:()=>true, safe:n=>n>=2},
  {name:'宽行',guard:'N ≥ 2', accepts:n=>n>=2, safe:n=>n>=2}
]
const policies=[
  {name:'先单列',rules:[0,1]},
  {name:'交换次序',rules:[1,0]},
  {name:'补上条件',rules:[2,0]},
  {name:'漏掉单列',rules:[2]}
]
const rules=computed(()=>policies[pick.value].rules.map(i=>versions[i]))
const tests=computed(()=>[1,2,17].map(n=>{
  const k=rules.value.findIndex(v=>v.accepts(n))
  return {n,k,safe:k>=0&&rules.value[k].safe(n)}
}))
</script>
<template>
  <Panel>
    <div class="controls">
      <button v-for="(policy,i) in policies" :key="i" type="button" :aria-pressed="pick===i" @click="pick=i">{{policy.name}}</button>
    </div>
    <div v-for="(rule,i) in rules" :key="i">{{i+1}}. {{rule.name}}版本　{{rule.guard}}</div>
    <div class="grid verdicts">
      <span>列数</span><span>选中版本</span><span>结果</span>
      <template v-for="test in tests" :key="test.n">
        <span>{{test.n}}</span><span>{{test.k<0?'无':rules[test.k].name}}</span>
        <span :class="test.safe?'selected':'warning'">{{test.k<0?'遗漏':test.safe?'满足前提':'越界'}}</span>
      </template>
    </div>
    <div class="note" aria-live="polite">{{[
      '走到宽行分支时，已经知道 N 不等于 1。',
      '首项总是通过。只有一列时，它也会尝试读取第二项。',
      '明确写出 N ≥ 2，宽行版本也可以排在前面。',
      '选中的版本都满足前提，列数为 1 的合法请求却没有去处。'
    ][pick]}}</div>
    <figcaption>行数为正。守卫从上到下检查，采用第一项通过的版本。表里只模拟选择，不执行越界读取。</figcaption>
  </Panel>
</template>
<style scoped>
.verdicts{grid-template-columns:1fr 1.5fr 1.25fr;margin-top:12px}
</style>
