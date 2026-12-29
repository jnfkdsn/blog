<script setup>
import {computed, ref} from 'vue'
import Panel from './Panel.vue'
const observe = ref(true), whole = ref(false)
const runs = computed(() => {
  if (observe.value && whole.value) return []
  return [3,7].map((x,i) => {
    const one = n => i===0 ? ['接收图 '+n,'执行 '+n] : ['执行 '+n]
    return observe.value ? [...one(1),'日志 '+x,...one(2)] : one(1)
  })
})
</script>
<template>
  <Panel title="捕获与执行 · 四组实测记录">
    <div class="switches">
      <button :aria-pressed="observe" @click="observe=!observe">宿主回调 · {{observe?'有':'无'}}</button>
      <button :aria-pressed="whole" @click="whole=!whole">整图要求 · {{whole?'开启':'关闭'}}</button>
    </div>
    <div aria-live="polite">
      <div v-for="(events,i) in runs" :key="i">
        <span class="sub">第 {{i+1}} 次请求 · 首行 {{i?'[2, −1, 4]':'[1, −2, 3]'}}</span>
        <div class="events"><span v-for="e in events" :key="e" :class="{marked:e.startsWith('日志'), build:e.startsWith('接收')}">{{e}}</span></div>
      </div>
      <div v-if="runs.length" class="note">两次合计收到 {{observe?2:1}} 张 FX 图，进入区域 {{observe?4:2}} 次。日志 {{observe?'[3, 7]':'为空'}}。</div>
      <div v-else class="note"><b>第一次调用即被拒绝</b>　捕获遇到必须由宿主执行的函数。后端收到 0 张图，没有写日志，未发第二次请求。</div>
    </div>
  </Panel>
</template>
<style scoped>
.events{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 14px}
.events span{padding:5px 9px;background:var(--vp-c-bg);border-radius:6px;border:1px solid var(--art-line);font-size:.86rem}
.events .build{border-style:dashed}
.events .marked{background:var(--art-tone);color:var(--art-accent)}
</style>
