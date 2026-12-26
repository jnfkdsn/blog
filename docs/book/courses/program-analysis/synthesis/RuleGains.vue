<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const low=['连续低位',8890,8890] as const
const ranges=['区间',1848,304] as const
const sets=[
  {name:'两端',steps:[low,['上界',796,130]]},
  {name:'加条件移位与区间',steps:[low,ranges,['同余 ab 0',972,64],['同余 ba 0',972,64],['同余 ab 1',1053,32],['同余 ba 1',1053,32],['常数 ab 2',270,10],['常数 ba 2',270,10]]},
  {name:'再加部分积',steps:[['部分积 ab',10332,10332],['区间',1848,2]]}
] as const
const stage=ref(1)
const limit=ref(2)
const steps=computed(()=>sets[stage.value].steps)
const earned=computed(()=>steps.value.slice(0,limit.value).reduce((n,x)=>n+x[2],0))
const current=computed(()=>steps.value[limit.value-1])
</script>
<template>
  <StudyFigure label="每条规则新增了多少确定位">
    <div class="controls">
      <button v-for="(s,i) in sets" :key="i" :aria-pressed="stage===i" @click="stage=i;limit=2">{{ s.name }}</button>
    </div>
    <div class="sheet">
      <div class="value">已确定 {{ earned }} 位　还差 {{ 10657-earned }} 位</div>
      <div class="track">
        <span v-for="(row,i) in steps.slice(0,limit)" :key="row[0]" :style="{width:row[2]*100/10657+'%'}" :class="{new:i===limit-1}" />
      </div>
      <div aria-live="polite">第 {{ limit }} 步　{{ current[0] }}<br>单独 {{ current[1] }} 位，重复 {{ current[1]-current[2] }} 位。<br><b>新增 {{ current[2] }} 位</b>。</div>
    </div>
    <div class="controls">
      <button v-for="(row,i) in steps" :key="row[0]" :aria-pressed="limit===i+1" @click="limit=i+1">{{ i+1 }}　{{ row[0] }}</button>
    </div>
    <div class="hint">按搜索记录中的选择顺序累加。满格是最佳模式能确定的 10,657 位。ab 和 ba 表示是否互换操作数，末尾数字为移位量。</div>
  </StudyFigure>
</template>
<style scoped>
.track{height:15px;display:flex;margin:12px 0;background:var(--line);border-radius:5px;overflow:hidden}
.track span{background:var(--ink)}
.track span.new{background:var(--accent)}
</style>
