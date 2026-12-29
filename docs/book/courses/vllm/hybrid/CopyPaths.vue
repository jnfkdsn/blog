<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const running = ref(false)
const phase = ref(2)
const group = ref(1)
// on/events.json · hit.steps[0] 和 B.steps[1]
const row = computed(() => {
  const i = group.value
  const working = 3 - i
  if (!running.value) {
    return {src: 6 + i, dst: working, working, keep: 6 + i, old: null}
  }
  return {src: working, dst: 17 + i, working, keep: 17 + i, old: i === 1 ? null : 12 + i}
})
</script>

<template>
<figure class="ve hy" data-demo="CopyPaths">
<div class="controls"><button :aria-pressed="!running" @click="running=false">新请求 C</button><button :aria-pressed="running" @click="running=true">运行中的 B</button></div>
<div class="controls"><button v-for="i in [0,1,2]" :key="i" :aria-pressed="group===i" @click="group=i">组 {{i}}</button></div>
<div class="controls"><button v-for="(s,i) in ['已安排','复制完成','前向结束']" :key="i" :aria-pressed="phase===i" @click="phase=i">{{s}}</button></div>
<div aria-live="polite">
  <div class="hy-row"><strong>组 {{group}} · 源 {{row.src}} → 目标 {{row.dst}}</strong><span>写入块 {{row.working}}</span></div>
  <div class="hy-path">
    <div :class="running?'hy-write':'hy-read'">块 {{row.src}} · 源<br/><strong>长度 {{phase===2 && running?927:768}}</strong></div>
    <span>→</span>
    <div :class="running?'hy-read':'hy-write'">块 {{row.dst}} · 目标<br/><strong>{{phase===0?'尚未就绪':'长度 '+(phase===2&&!running?771:768)}}</strong></div>
  </div>
  <div class="hy-note" v-if="running">
    <strong>B 的快照登记在块 {{row.keep}}</strong><br/>
    B 自己继续写块 {{row.working}}。
    <template v-if="row.old">A 更早登记的块 {{row.old}} 还在。后来的 C 会先取 {{row.old}}。</template>
    <template v-else>A 的这一份已被驱逐。后来的 C 取 B 补存的块 18。</template>
  </div>
  <div class="hy-note" v-else>
    <strong>A 的快照留在块 {{row.keep}}</strong><br/>
    C 首次提交就使用目标块 {{row.working}} 更新自己的状态。
  </div>
</div>
<figcaption>比较两组独立记录。C 直接跟在 A 后面，或先驱逐 A 的一份快照，再由 B 补存。橙色为继续更新的一端，绿色为保留的一端。切换 B 的三个组，比较后继请求能查到哪一份。</figcaption>
</figure>
</template>
