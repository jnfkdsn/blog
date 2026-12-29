<script setup>
import { ref, computed } from 'vue'
import Panel from '../planning/Diagram.vue'
const mode = ref(2)
const stop = ref(false)
const actions = ['绑定 c','乘法','绑定 y','后处理','交付']
const rows = computed(() => {
  const end = stop.value ? 4 : 5
  return actions.slice(0,end).map((label,i) => {
    const group = mode.value === 2 && i > 0 && i < 4
    const index = !mode.value ? 0 : mode.value === 1 ? i+1 : Math.min(i+1, i===4 ? 3 : 2)
    return { label, index, group, first: !group || i===1 }
  })
})
</script>

<template>
  <Panel title="同一对内核，谁发起下一步">
    <div class="switches"><button v-for="(n,i) in ['直接调用','解释计划','混合执行']" :key="n" :aria-pressed="mode===i" @click="mode=i">{{ n }}</button></div>
    <label><input type="checkbox" v-model="stop"> 在后处理内中断</label>
    <div v-for="(r,i) in rows" :key="i" class="step">
      <span class="sub">pc {{i}}</span>
      <span class="node" :class="{now:r.group,alert:stop && i===3}">{{r.label}}</span>
      <span>{{r.index && r.first ? '分派 '+r.index : r.group ? '区域内部' : '宿主代码'}}</span>
    </div>
    <div class="note" aria-live="polite">外层分派 {{rows[rows.length-1].index}} 次。乘法和后处理各进入一次。{{stop?'pc 3 报错，没有进入交付。':'pc 4 完成交付。'}}</div>
  </Panel>
</template>
<style scoped>
.step {display:grid;grid-template-columns:3em 1fr 5em;align-items:center;gap:10px;margin:6px 0}
</style>
