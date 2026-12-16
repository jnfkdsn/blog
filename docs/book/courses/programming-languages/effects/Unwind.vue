<script setup>
import { ref } from 'vue'
import runs from '../../../../../examples/programming-languages/semantics/results/effects.json'
const r = runs.rescue
const steps = [...r.frames, [], []]
const names = { left: '加法，等待左操作数，再求 emit 9', emit: '输出，等加法的结果', catch: '处理异常，把编号绑定到 k' }
const notes = ['左操作数抛出了异常。下一步弹出加法帧，跳过 emit 9。', '外层 emit 也等不到参数。它不会产生事件。', '遇到处理程序。取下这一帧，再用 k = 2 进入处理式。', '求值 !p + k。沿用发生异常时的存储。', '正常结束，得到 ' + r.value + '。']
const at = ref(0)
</script>

<template>
  <figure class="unwind">
    <div class="nav" role="group" aria-label="选择异常传播步骤">
      <button :disabled="at===0" @click="at--">上一步</button>
      <span>{{ at+1 }} / {{ steps.length }}</span>
      <button :disabled="at===steps.length-1" @click="at++">下一步</button>
    </div>
    <div aria-live="polite">
      <div class="state">{{ at<3 ? '抛出 2' : at===3 ? '进入处理式' : '返回 '+r.value }}</div>
      <div class="stack">
        <div class="frame" v-for="(f,i) in [...steps[at]].reverse()" :key="f" :class="{first:i===0}">
          <b>{{ i===0 ? '栈顶' : '' }}</b>{{ names[f] }}
        </div>
        <div v-if="!steps[at].length" class="frame">原来的三帧都已离开</div>
      </div>
      <div class="status"><span>p 指向的格子　{{ r.cell }}</span><span>已输出　[{{ r.events.join(', ') }}]</span></div>
      <div class="note">{{ notes[at] }}</div>
    </div>
    <figcaption>每次只取下最上面一帧。最后一步合并了处理式内部的普通求值。</figcaption>
  </figure>
</template>

<style scoped>
.unwind{margin:24px 0;border:1px solid var(--vp-c-divider);border-radius:12px;padding:16px;font-size:15px}
.nav,.status{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
button{font:inherit;background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);padding:6px 14px;border-radius:7px}
button:disabled{opacity:.5;cursor:default}
.state{margin:14px 0 4px;font-weight:600}
.stack{display:flex;flex-direction:column;justify-content:flex-end;min-height:146px}
.frame{padding:8px;border-left:3px solid var(--vp-c-divider);background:var(--vp-c-bg-soft);margin:2px 0;line-height:1.55}
.frame b{display:inline-block;min-width:3em;font-size:13px}
.first{color:var(--vp-c-brand-1);border-color:currentColor;background:var(--vp-c-brand-soft)}
.status{border-bottom:1px solid var(--vp-c-divider);padding:12px 0}
.note{margin:12px 0 6px;min-height:3.5em}
figcaption{font-size:13px;color:var(--vp-c-text-2)}
@media(max-width:500px){.unwind{padding:10px;font-size:14px}}
</style>
