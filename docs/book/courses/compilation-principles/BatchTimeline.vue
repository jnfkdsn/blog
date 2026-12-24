<script setup>
import { computed, ref } from 'vue'
import StorageFigure from './StorageFigure.vue'

const slots = ref(2)
const batch = ref(2)
const labels = ['上传','计算','回传']
const plan = computed(() => {
  const free = Array(slots.value).fill(0), available = [0,0,0]
  return Array.from({length:5},(_,i)=>{
    const slot = i%slots.value
    let ready=free[slot]
    const row=[2,3,2].map((d,j)=>{
      const lo=Math.max(available[j],ready)
      ready=available[j]=lo+d
      return [lo,ready]
    })
    free[slot]=ready
    return row
  })
})
const last = computed(()=>plan.value[4][2][1])
const idle = computed(() => plan.value.slice(1).reduce(
  (total,row,i) => total+row[1][0]-plan.value[i][1][1], 0))
const pct = x => (x/last.value*100)+'%'
const previous = computed(()=>batch.value-slots.value)
</script>
<template>
  <StorageFigure>
    <div class="controls">
      <button type="button" v-for="n in 3" :key="n" :aria-pressed="n===slots" @click="slots=n">{{n}} 个槽</button>
      <b>完工时刻 {{last}}</b>
    </div>
    <div class="swim" v-for="(label,j) in labels" :key="label">
      <div>{{label}}</div>
      <div class="bar">
        <span v-for="(row,i) in plan" :key="i" :style="{left:pct(row[j][0]),width:pct(row[j][1]-row[j][0])}"
          :class="{current:i===batch,prior:i===previous}" :title="label+' '+i+' ['+row[j]+')'">{{i}}</span>
      </div>
    </div>
    <div class="swim"><div></div><div class="ticks"><span>0</span><span>时间 →</span><span>{{last}}</span></div></div>
    <div class="controls">批号
      <button v-for="n in 5" :key="n" type="button" :aria-pressed="batch===n-1" @click="batch=n-1">{{n-1}}</button>
    </div>
    <div class="note" aria-live="polite">
      <b>批 {{batch}} 使用槽 {{batch%slots}}。</b>
      <span v-if="previous>=0">同槽上一批 {{previous}} 在 {{plan[previous][2][1]}} 归还。</span>
      <span v-else>首次使用这个槽。</span>
      <div class="parts">
        <span v-for="(times,i) in plan[batch]" :key="i">{{labels[i]}} [{{times[0]}}, {{times[1]}})</span>
      </div>
      计算单元在五批之间共空闲 {{idle}} 个时间单位。
    </div>
    <figcaption>每行是一种资源，块中数字为批号，空白处表示空闲。深色为选中批次，描边为同槽上一批。横轴随完工时刻缩放。</figcaption>
  </StorageFigure>
</template>
<style scoped>
.swim{display:grid;grid-template-columns:2.4em 1fr;align-items:center;margin-top:6px}
.swim .bar{position:relative;height:32px;background:var(--paper);border-radius:4px}
.bar span{position:absolute;box-sizing:border-box;text-align:center;height:100%;line-height:30px;border-radius:5px;background:var(--soft);border:1px solid var(--paper);font-weight:600}
.bar .current{background:var(--vp-c-brand-3);color:var(--vp-c-white)}
.bar .prior{border-color:var(--accent);color:var(--accent)}
.ticks,.parts{display:flex;flex-wrap:wrap;justify-content:space-between;gap:0 6px}
.ticks{font-size:12px;color:var(--vp-c-text-2)}
.parts{margin:4px 0}
</style>
