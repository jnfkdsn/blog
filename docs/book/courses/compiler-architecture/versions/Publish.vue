<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const frozen=ref(false), time=ref(3)
const rows=computed(()=>[
 ['0','甲取得第 7 代',frozen.value?'登记五行版 · 参数 7':'登记五行版'],
 ['4','更新到第 8 代',frozen.value?'撤销旧任务的发布资格':'保留登记'],
 ['6','乙取得第 8 代',frozen.value?'另建五行版 · 参数 8':'有同一个任务在编译'],
 ['10','第一个任务完成',frozen.value?'旧结果不能发布':'通过验证，发布五行版'],
 ['16',frozen.value?'第二个任务完成':'没有新任务',frozen.value?'验证并发布第 8 代代码':'仍用同一入口'],
 ['17','丙取得第 8 代',frozen.value?'调用第 8 代专用入口':'传进第 8 代参数']
])
</script>
<template>
  <Diagram title="同样是五行，乙与甲需要的代码是否相同？">
    <div class="switches"><button :aria-pressed="!frozen" @click="frozen=false">运行时传参</button><button :aria-pressed="frozen" @click="frozen=true">冻结权重和偏置</button></div>
    <div class="sub">选择一个时刻，查看当时可用的专用入口</div>
    <button v-for="([t,e,d],i) in rows" :key="t" class="event" :aria-pressed="time===i" @click="time=i">
      <b>{{t}}</b><span>{{e}}</span><span>{{d}}</span>
    </button>
    <div class="note" aria-live="polite">已启动 {{frozen && time>=2?2:1}} 次编译。{{time<(frozen?4:3)?'只有通用版可选。':frozen?'可选 E5_8(X)。':'可选 E5(X, W, b)。'}}</div>
  </Diagram>
</template>
<style scoped>
.system-study button.event {display:grid;grid-template-columns:1.3rem 4fr 5fr; gap:6px;text-align:left;align-items:center;width:100%;margin:6px 0; line-height:1.5;}
</style>
