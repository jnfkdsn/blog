<script setup>
import { computed, ref } from 'vue'
const people = ['甲','乙']
const contributions = [5, -4]
const order = ref([])
const simulation = computed(() => {
  const read = [null, null]
  const count = [0, 0]
  let total = 0
  const trace = order.value.map(k => {
    const before = total
    const reading = count[k]++ === 0
    if (reading) read[k] = total
    else total = read[k] + contributions[k]
    return { k, before, total, action: reading ? '读到 ' + total :
      '写入 ' + read[k] + (k ? ' − 4' : ' + 5') + ' = ' + total }
  })
  return { trace, read, count, total }
})
</script>
<template>
  <figure class="two-updates">
    <div class="states">
      <span>甲贡献 +5</span><strong>共享 s = {{ simulation.total }}</strong><span>乙贡献 −4</span>
    </div>
    <div class="choices" role="group" aria-label="选择下一步">
      <button v-for="(name,k) in people" :key="k" type="button"
              :disabled="simulation.count[k]===2" @click="order.push(k)">
        {{name}} · {{['读取 s', '写回 ' + (simulation.read[k]+contributions[k]), '已完成'][simulation.count[k]]}}
      </button>
    </div>
    <div class="events" aria-live="polite">
      <div v-for="(item,n) in simulation.trace" :key="n" class="event">
        <b>{{n+1}}　{{people[item.k]}}</b>
        <span>{{item.action}}</span>
        <span>s = {{ item.total }}</span>
      </div>
      <div v-if="order.length<4" class="note">还剩 {{4-order.length}} 步。可以切换执行者。</div>
      <div v-else class="note">
        {{simulation.total===1 ? '两份贡献都已计入，和为 1。' :
          '两边都读到了 0。'+(simulation.total===5 ? '乙的 −4' : '甲的 5')+' 被覆盖了。'}}
      </div>
    </div>
    <div class="presets">
      <button type="button" @click="order=[]">重置</button>
      <button type="button" @click="order=[0,1,0,1]">都先读</button>
      <button type="button" @click="order=[0,0,1,1]">依次完成</button>
    </div>
    <figcaption>只追踪两份部分和的合并，还没有加偏置。</figcaption>
  </figure>
</template>
<style scoped>
.two-updates{--ink:#07665a;--tint:#d7f2ea;margin:24px 0;background:var(--vp-c-bg-soft);padding:16px;border-radius:14px;font-size:14px;line-height:1.65;font-variant-numeric:tabular-nums}
:global(.dark .two-updates){--ink:#8debd7;--tint:#103e39}
.states,.event{display:flex;justify-content:space-between;gap:4px;align-items:baseline}
.states strong,.event b{color:var(--ink)}
.choices,.presets{display:flex;gap:9px;margin:12px 0}
button{background:var(--vp-c-bg);border:1px solid var(--vp-c-divider);border-radius:8px;padding:5px 12px;min-height:38px}
.choices button{flex:1}
button:enabled:hover,button:focus-visible{border-color:var(--ink);background:var(--tint);color:var(--ink)}
button:disabled{opacity:0.58;cursor:default}
.event{padding:6px 9px;border-bottom:1px solid var(--vp-c-divider)}
.events{background:var(--vp-c-bg);border-radius:8px}
.note{padding:9px}
figcaption{color:var(--vp-c-text-2);font-size:13px}
@media(max-width:500px){.two-updates{font-size:13px;padding:11px}button{padding:5px 8px}.states span{font-size:12px}.presets{gap:6px}}
</style>
