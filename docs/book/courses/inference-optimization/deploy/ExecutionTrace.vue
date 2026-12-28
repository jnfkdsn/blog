<script setup>
import { computed, ref } from 'vue'
import steps from '../../../../../examples/inference-optimization/results/deploy/engine/steps.json'
import trace from '../../../../../examples/inference-optimization/results/deploy/engine/trace.json'
import './plots.css'

const turn = ref(0)
const focus = ref(0)
const batch = computed(() => steps.replay[turn.value])
const events = computed(() => trace['replay-' + turn.value])
const compiled = steps.env.counters
const name = computed(() => batch.value.order[focus.value])
const take = computed(() => batch.value.take[focus.value])
const start = computed(() => batch.value.starts[focus.value])
const previous = computed(() => batch.value.positions[start.value])
const continued = computed(() => !turn.value && name.value === 'A')

function span(first, last) {
  return first === last ? String(first) : first + '–' + last
}
function switchTurn(i) {
  if (turn.value !== i) focus.value = 0 // A occurs in both batches.
  turn.value = i
}
</script>

<template>
  <figure class="runfig deploy-plot execution-trace">
    <div class="frame">
      <div class="heading">沿一条请求追踪两轮分段重放</div>
      <div class="controls" role="group" aria-label="执行轮次">
        <button v-for="(label, i) in ['第一轮 A、B', '第二轮 A、C']" :key="i"
                :aria-pressed="turn === i" @click="switchTurn(i)">{{ label }}</button>
      </div>
      <div class="rowmap" role="group" aria-label="选择本轮请求">
        <button v-for="(id, i) in batch.order" :key="id" :aria-pressed="i === focus"
                @click="focus = i">请求 {{ id }}<br>第 {{ span(batch.starts[i], batch.take[i]) }} 行</button>
      </div>
      <div class="flow" aria-live="polite">
        <div class="node active">
          <small>调度与打包 · {{ name }}</small>
          已有 {{ previous }} 项历史，新增 <b>{{ batch.scheduled[name] }}</b> 项
          <div>位置 {{ span(previous, batch.lengths[focus]-1) }}，末项编号 {{ batch.ids[take] }}</div>
        </div>
        <div class="node shared">
          <small>全批共用 · 模型执行器</small>
          有效 {{ batch.n }} 行 → 选择 <b>{{ batch.body[0] }} 行图</b>
          <div class="rule">{{ compiled.num_piecewise_graphs_seen }} 个程序段 · 已备 {{ compiled.num_cudagraph_captured }} 个图实例</div>
          <div class="device">
            <div><b>{{ events.graph_sizes.length }}</b> 次重放<br>图内 {{ events.total.from_graph }} 个内核</div>
            <div><b>{{ batch.layers }}</b> 次注意力<br>每层写 {{ batch.slots.length }} 个槽</div>
          </div>
          <div>重放与注意力交替。整步共 {{ events.total.kernel }} 个内核</div>
        </div>
        <div class="branches">
          <div class="node active">
            <small>每层写回 · {{ name }}</small>
            页 {{ batch.tables[focus].join('、') }}
            <div>写槽 <b>{{ span(batch.slots[start], batch.slots[take]) }}</b></div>
            历史长 {{ batch.lengths[focus] }}
          </div>
          <div class="node active">
            <small>末行取分 · {{ name }}</small>
            行 {{ take }} → <span>投影行 {{ focus }}</span>
            <div>选出 <b>{{ batch.greedy[focus] }}</b></div>
            预测位置 {{ batch.lengths[focus] }}
          </div>
        </div>
        <div class="result" v-if="continued">下一轮保留页 11，在第 0 行读入 6602，位置 16 的 K、V 写入新页 14。</div>
        <div class="result" v-else>{{ name }} 达到生成上限。返回 [{{ batch.answer[name].join(', ') }}]，末项没有再写入 KV。</div>
      </div>
    </div>
    <figcaption>按钮标出真实输入行的范围，宽度不表示行数。下方两支分别追踪持久状态与词元，写页发生在各层注意力内。两轮的调用、状态和设备计数取自同一配置的分次采集。</figcaption>
  </figure>
</template>

<style scoped>
.execution-trace { --gap: 1.45rem }
.rowmap, .device, .branches { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:8px }
.rowmap button { font-size:14px }
.flow { text-align:center }
.node, .branches { position:relative; margin-top:var(--gap) }
.node { padding:8px 6px; border:1px solid var(--rule); border-radius:8px }
.node::before { content:'↓'; position:absolute; bottom:100%; left:50%; transform:translateX(-50%); line-height:var(--gap); color:var(--quiet) }
.node small { display:block; font-size:13px; font-weight:600; color:var(--quiet) }
.active { border-color:var(--tone) }
.active small, .active b { color:var(--tone) }
.shared { background:var(--box) }
.rule { margin:5px auto; padding-top:5px; border-top:1px solid var(--rule); font-size:13px }
.device > div { background:var(--vp-c-bg); border-radius:5px; padding:5px 1px }
.device { margin-bottom:6px }
.device b { color:var(--alert) }
.branches span { white-space:nowrap }
.branches .node { margin-top:0 }
@media(max-width:430px) {
  .flow, .rowmap button { font-size:13px }
  .node small { font-size:12px }
  .branches, .device { gap:5px }
}
</style>
