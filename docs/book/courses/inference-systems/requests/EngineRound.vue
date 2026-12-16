<script setup>
import { computed, ref } from 'vue'
import merged from '../../../../../examples/inference-systems/results/merge.json'
import aborted from '../../../../../examples/inference-systems/results/cancel.json'

const step = ref(1)
const cancel = ref(false)
const trace = computed(() => cancel.value ? aborted : merged)
const turn = computed(() => trace.value.turns[step.value])
const next = computed(() => trace.value.turns[step.value + 1]?.plan.rows ?? [])
const batch = computed(() => turn.value.plan.rows)
const requests = computed(() => {
  const { start, end, plan } = turn.value
  return [...new Set(plan.rows.map(r => r[0]))].map(name => {
    const rows = plan.rows.filter(r => r[0] === name)
    const events = trace.value.events.filter(([t, n]) => n === name && t > start && t <= end)
    const event = kind => events.find(e => e[2] === kind)
    const pos = rows[0][1]
    const commit = event('commit')
    const message = event('send')
    const following = next.value.filter(r => r[0] === name)
    return {
      name, pos, count: rows.length, tokens: rows.map(r => r[2]).join('、'),
      readout: plan.next[name], token: commit?.[4],
      scoreRow: plan.score.find(s => s[0] === name)?.[2],
      score: event('score')?.[4], canceled: event('cancel')?.[0],
      next: following.length ? '下轮输入 ' + following.map(r => r[2]).join('、') : '退出，解除 KV 引用',
      delivery: message ? '发送 ' + message[4].join('、') : commit ? '暂存 ' + commit[4] : '撤下待发的 ' + event('cancel')[3].join('、')
    }
  })
})
</script>

<template>
  <figure class="engine">
    <div class="controls" role="group" aria-label="选择执行轮次">
      <button v-for="(_, i) in trace.turns" :key="i" type="button"
              :aria-pressed="step === i" @click="step = i">第 {{ i + 1 }} 轮</button>
    </div>
    <label><input type="checkbox" v-model="cancel"> 在第 3 轮取消 A</label>
    <div class="diagram" aria-live="polite">
      <div class="clock">第 {{ step + 1 }} 轮 · {{ turn.start }}–{{ turn.end }} ms</div>
      <div class="entry">提示经分词后加入请求表</div>
      <div class="path">
        <div class="node state">
          <b>请求表与调度器</b>
          <div v-for="r in requests" :key="r.name">
            <strong>{{ r.name }}</strong> 已算 {{ r.pos }} 个位置，本轮输入 {{ r.tokens }}
          </div>
        </div>
        <div class="arrow">↓</div>
        <div class="node">
          <b>批次行表</b>
          <div class="rows">
            <span v-for="([name, pos], i) in batch" :key="i">行 {{ i }} · {{ name }}{{ pos }}</span>
          </div>
        </div>
        <div class="arrow">↓</div>
        <div class="node compute">
          <b>模型执行器 ⇄ KV Cache</b>
          <div v-for="r in requests" :key="r.name" class="slots">
            <strong>{{ r.name }}</strong>
            <span v-for="p in r.pos + r.count" :key="p" :class="{fresh:p > r.pos}">{{ p - 1 }}</span>
            <small>新增 {{ r.count }}</small>
          </div>
        </div>
        <div class="arrow">↓</div>
        <div class="node">
          <b>词表投影、选择与计分</b>
          <div v-for="r in requests" :key="r.name">
            <strong>{{ r.name }}</strong> ·
            <span v-if="r.canceled != null">{{ r.canceled }} ms 取消，丢弃行 {{ r.readout }}</span>
            <span v-else>行 {{ r.readout }} → 提交 {{ r.token }}</span>
            <div v-if="r.score != null">行 {{ r.scoreRow }} → 提示计分 {{ r.score.toFixed(5) }}</div>
          </div>
        </div>
        <div class="fork"><span>↙</span><span>↘</span></div>
        <div class="dest">
          <div class="node state">
            <b>更新请求表</b>
            <div v-for="r in requests" :key="r.name"><strong>{{ r.name }}</strong> {{ r.next }}</div>
          </div>
          <div class="node out">
            <b>输出队列</b>
            <div v-for="r in requests" :key="r.name"><strong>{{ r.name }}</strong> {{ r.delivery }}</div>
          </div>
        </div>
      </div>
      <div class="ends"><span>↺ 下一轮调度</span><span>↓ 已发送的片段到达客户端</span></div>
    </div>
    <figcaption>数据来自两层模型的合并发送与取消记录。A3 表示请求 A 的位置 3。KV 方格中的数字是序列位置，描边的格子是本轮新增位置。取消时仍画出本轮计算，结果随后丢弃。时刻由实验给定。</figcaption>
  </figure>
</template>

<style scoped>
.engine {margin:1.5rem 0;font-size:14px;line-height:1.65;container-type:inline-size}
.controls,.fork,.dest,.ends {display:grid;grid-template-columns:1fr 1fr;gap:8px}
.controls {grid-template-columns:repeat(4,1fr);gap:5px}
button {border:1px solid var(--vp-c-divider);border-radius:7px;padding:7px 0}
button[aria-pressed=true] {background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);border-color:var(--vp-c-brand-2);font-weight:650}
button:focus-visible {outline:2px solid var(--vp-c-brand-1);outline-offset:1px}
label {display:inline-flex;align-items:center;cursor:pointer;gap:8px;padding:9px 0}
input {appearance:auto;accent-color:var(--vp-c-brand-1);width:1rem;height:1rem}
.diagram {background:var(--vp-c-bg-soft);border-radius:12px;padding:14px;text-align:center;font-variant-numeric:tabular-nums}
.clock {font-weight:650;color:var(--vp-c-brand-1)}
.entry,.ends,figcaption {font-size:13px;color:var(--vp-c-text-2)}
.entry {margin:3px auto 7px}
.path {position:relative;margin-left:18px}
.path::before {content:'';position:absolute;top:35px;bottom:35px;left:-14px;width:13px;border:1.5px solid var(--vp-c-brand-2);border-right:0;border-radius:10px 0 0 10px}
.path::after {content:'';position:absolute;top:31px;left:-7px;border:5px solid transparent;border-left-color:var(--vp-c-brand-2)}
.node {background:var(--vp-c-bg);border:1px solid var(--vp-c-divider);border-radius:8px;padding:7px 8px}
.node b {display:block;font-weight:650}
.node strong {color:var(--vp-c-brand-1)}
.state {border-color:var(--vp-c-brand-2)}
.out {border-style:dashed}
.arrow,.fork {font-size:16px;line-height:1.3;color:var(--vp-c-text-2)}
.slots,.rows {display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:5px;margin:4px auto 0}
.slots span,.rows span {background:var(--vp-c-bg-soft);border:1px solid transparent;border-radius:4px;padding:0 5px;min-width:24px;font-size:13px}
.slots .fresh {background:var(--vp-c-brand-soft);border-color:var(--vp-c-brand-2);color:var(--vp-c-brand-1)}
.slots small {font-size:12px}
.ends {margin:6px 0 0 18px}
figcaption {margin-top:8px}
@container (max-width:400px) {
  .diagram,.controls {font-size:13px}
  .diagram {padding:10px 5px}
  .slots,.rows {gap:3px}
  .node {padding:6px 3px}
  .slots span,.rows span {font-size:12px;min-width:19px;padding:0 3px}
  .ends {font-size:12px}
}
</style>
