<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {computed,ref} from 'vue'
const bias=ref(1), turn=ref(1)
const step=computed(()=>{
  const i=turn.value, prior=[0,i*bias.value,2], after=[0,i+bias.value,2]
  return {prior,after,first:prior[i],second:after[i]}
})
</script>
<template>
  <StudyFigure label="同一格写两次，分别影响下一轮和本轮">
    <div class="controls">
      <button v-for="b in [1,2]" :key="b" :aria-pressed="bias===b" @click="bias=b">偏置 {{b}}</button>
      <button v-for="i in [0,1]" :key="i" :aria-pressed="turn===i" @click="turn=i">i = {{i}}</button>
    </div>
    <div class="grid" aria-live="polite">
      <span>物理格号</span><b v-for="n in 4" :key="n">{{n-1}}</b>
      <span>索引表</span><span>—</span><span v-for="n in 3" :key="n" :class="{value:n===turn+1}">[{{n-1}}]</span>
      <span>目标视图</span><span v-for="n in 3" :key="n" :class="{write:n===3}">[{{n-1}}]</span><span>—</span>
      <span>写前</span><span class="sheet">8</span>
      <span v-for="(x,j) in step.prior" :key="j" class="sheet" :class="{active:turn===j}">{{x}}</span>
      <span>写后</span><span class="sheet">8</span>
      <span v-for="(x,j) in step.after" :key="j" class="sheet" :class="{active:turn===j,write:j===1}">{{x}}</span>
    </div>
    <div class="hint">底色是本轮读取，粗下划线是写入。这里只画共享存储的前四格。</div>
    <div class="sheet">先读 {{step.first}}，向第 2 格写 {{turn+bias}}，重读得到 {{step.second}}。<br>
      <b class="value">{{step.second===3?'越界，保留第一轮的事件 10':'本轮报告 '+10*(step.second+1)}}</b>
      <span v-if="turn">。若复用旧值会报告 {{10*(step.first+1)}}。</span>
    </div>
  </StudyFigure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:auto repeat(4,1fr);align-items:center;gap:5px;text-align:center;margin-bottom:10px}
.grid .sheet{padding:6px 0}.grid .write{border-bottom:3px solid var(--accent);font-weight:bold}
</style>
