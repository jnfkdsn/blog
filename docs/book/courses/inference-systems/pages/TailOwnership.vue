<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
import traces from '../../../../../examples/inference-systems/results/ownership.json'
const modes = {
  retry: ['三页 · 同批申请', 2],
  serial: ['三页 · 分别提交', 2],
  overlap: ['四页 · 同批申请', 2],
  pinned: ['四页 · 保留旧读取', 3]
}
const mode = ref('retry')
const i = ref(2)
const steps = computed(() => traces[mode.value])
const state = computed(() => steps.value[i.value])
const highlight = computed(() => {
  const s = state.value
  const [action, name] = s.event
  if (s.refused) return 'G 申请失败。B 的临时表还在，旧页 1 仍有两位持有者。'
  if (action === 'drop') return '父请求退出。B 和 G 共用一张满页和一张尾页。'
  if (action === 'pin') return '保存一次对旧表的读取。读取结束前，页 1 不能原地写入。'
  if (action === 'complete') return '最后一次读取结束，页 1 回到空闲集合。'
  if (action === 'abort') return '撤销 B 的写入，归还页 2。两条分支的旧表都没有变化。'
  if (action === 'prepare') return s.copies
    ? name+' 复制旧尾页的前 15 项，新结果写入页 '+s.drafts[name][1]+'。原表仍然有效。'
    : 'G 独占旧尾页，直接写最后一个槽。暂时还没有发布新长度。'
  if (name === 'G') return s.readers[1] ? '两条分支都已提交。没有请求持有页 1，但旧读取尚未结束。' : '两条分支各写了一个位置。现在只占三页。'
  if (s.readers[1]) return 'B 提交后只剩 G 持有页 1。旧读取使 G 仍然需要复制。'
  return s.drafts.G ? 'B 提交，G 还可以撤销，所以 G 仍然持有旧尾页。' : 'B 提交。页 1 现在归 G 独占。即使没有空闲页，G 也能写。'
})
function switchTo(k) { mode.value = k; i.value = modes[k][1] }
function label(step) {
  const [action, name] = step.event
  if (action==='drop') return '开始'
  if (action==='pin') return '开始读'
  if (action==='complete') return '结束读'
  return name+' '+({prepare:'申请',commit:'提交',abort:'撤销'})[action]
}
function users(p) {
  return ['B','G'].filter(n => state.value.owners[n].includes(p) || state.value.drafts[n]?.includes(p)).join('、')
}
</script>
<template>
  <figure class="perf ownership">
    <div class="sheet">
      <div class="opts">
        <button v-for="([title], k) in modes" :key="k" :aria-pressed="k===mode" @click="switchTo(k)">{{title}}</button>
      </div>
      <div class="branches">
        <div v-for="n in ['B','G']" :key="n">
          <strong>分支 {{ n }}</strong>
          <div>原表 [{{ state.owners[n].join(', ') }}]</div>
          <div :class="{active:state.drafts[n]}">临时表 {{state.drafts[n] ? '['+state.drafts[n].join(', ')+']' : '—'}}</div>
        </div>
      </div>
      <div class="frames">
        <div v-for="(count,p) in state.refs" :key="p" :class="{tail:p===1,available:state.free.includes(p)}">
          <b>页 {{p}}</b>
          <div>{{users(p) || (state.readers[p] ? '仅旧读取' : '空闲')}}</div>
          <small>持有 {{count}} · 读 {{state.readers[p]}}</small>
        </div>
      </div>
      <div class="line"><span>第 {{i+1}} / {{steps.length}} 步 · {{label(state)}}</span><b>空闲 {{state.free.length}} 页</b></div>
      <input type="range" v-model.number="i" min="0" :max="steps.length-1" aria-label="写入与提交步骤">
      <div class="line">
        <button :disabled="i===0" @click="i--">上一步</button>
        <button :disabled="i===steps.length-1" @click="i++">下一步</button>
      </div>
      <output aria-live="polite">{{highlight}}</output>
    </div>
    <figcaption>从父请求退出时开始回放。色框标记旧尾页。持有数按请求去重，读数单独统计尚未结束的快照。三页同批申请失败后，继续向右看撤销与重试。</figcaption>
  </figure>
</template>
<style scoped>
.branches,.frames{display:grid;gap:8px;margin:14px 0}
.branches{grid-template-columns:1fr 1fr}
.frames{grid-template-columns:repeat(auto-fit,minmax(110px,1fr))}
.branches>div,.frames>div{border:1px solid var(--vp-c-divider);background:var(--vp-c-bg);border-radius:8px;padding:9px}
.frames>div{text-align:center}
.frames .tail{border-color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.frames .available{border-style:dashed}
.active{color:var(--vp-c-brand-1)}
button:disabled{opacity:.45;cursor:default}
output{display:block;min-height:3.5em}
@media(max-width:450px){.frames{grid-template-columns:1fr 1fr}.branches>div{padding:6px}}
</style>
