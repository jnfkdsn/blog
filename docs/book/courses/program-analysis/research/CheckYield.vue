<script setup lang="ts">
import StudyFigure from "../StudyFigure.vue"
import {computed,ref} from 'vue'
const mode=ref(1), runtime=ref(false)
// result rows from project/study.py. Last column is the full expression oracle.
const data=[
  [[2241,3645,3645,3645,3645],[12544,28672,28672,28672,28672]],
  [[370,535,703,792,792],[1032,1632,2420,2688,2688]],
  [[308,493,661,721,778],[740,1424,2232,2416,2584]]
]
const names=['简单规则','两端','部分积与区间','最佳乘积掩码']
const ns=computed(()=>data[mode.value][Number(runtime.value)])
</script>
<template>
  <StudyFigure label="同一批乘法，换一种检查">
    <div class="controls">
      <button v-for="(name,i) in ['偶数','小于 8','模加一后小于 8']" :key="i" :aria-pressed="mode===i" @click="mode=i">{{name}}</button>
    </div>
    <div class="controls">
      <button :aria-pressed="!runtime" @click="runtime=false">按程序计</button>
      <button :aria-pressed="runtime" @click="runtime=true">按执行计</button>
    </div>
    <div aria-live="polite">
      <div>{{runtime?'65,536 次执行':'6,561 个程序'}}中可省 {{ns[4]}} {{runtime?'次':'处'}}。</div>
      <div v-for="(name,j) in names" :key="j" class="method">
        <div>{{name}} <b>{{ns[j]}} / {{ns[4]}}</b></div>
        <div class="track"><span :style="{width:100*ns[j]/ns[4]+'%'}"></span></div>
      </div>
      <strong class="value">部分积与区间比两端多省 {{ns[2]-ns[1]}} {{runtime?'次':'处'}}。</strong>
      <div class="hint">每条横线的全长是这项检查能省下的总量。{{mode===2?'即使得到最佳乘积掩码，也可能在加一前丢掉信息。':'检查只读取乘积中的一个位。'}}</div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.method{margin:12px 0}.method b{float:right}.track,.track span{height:9px;border-radius:6px}.track{margin-top:4px;background:var(--line)}.track span{display:block;background:var(--ink)}
</style>
