<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const n = ref(2)
const input = ref(0)
const rows = computed(() => Array.from({length: n.value+1}, (_,i) => {
  const x = input.value ? [10,20] : [2,3]
  return x.map(a=>a + i*(i+1)/2)
}))
</script>
<template>
<Panel title="改变展开次数和请求中的两个整数">
  <span class="sub">构图时，n 决定有几条加法</span>
  <div class="switches"><button v-for="k in [0,1,2,3]" :key="k" :aria-pressed="n===k" @click="n=k">n = {{k}}</button></div>
  <span class="sub">调用时，只有 %0 能收到新数据</span>
  <div class="switches"><button v-for="(v,i) in ['[2, 3]','[10, 20]']" :key="i" :aria-pressed="input===i" @click="input=i">{{v}}</button></div>
  <div aria-live="polite">
    <div class="row" v-for="(r,i) in rows" :key="i">
      <span>{{i ? 'i = '+(i-1) : '入口'}}</span>
      <div class="state"><span class="mono">{{i ? '%'+i+' = %'+(i-1)+' + '+i : '%0'}}</span><b>[{{r.join(', ')}}]</b></div>
    </div>
    <div class="note">返回 %{{n}}。{{n===0?'循环体从未进入，直接取输入。':'调用者看到 '+n+' 次加法，程序里没有循环计数器。'}}</div>
  </div>
</Panel>
</template>
<style scoped>
.state {display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px}
</style>
