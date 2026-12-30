<script setup>
import { computed, ref } from 'vue'
import Diagram from '../planning/Diagram.vue'

const keep = ref(true)
const inplace = ref(false)
const finished = ref([])
const fork = computed(() => keep.value && !inplace.value)
// Show only tasks that touch the original allocation of C.
const levels = computed(() => {
  if (fork.value) return [['F', 'C']]
  const steps = [['F']]
  if (keep.value) steps.unshift(['C'])
  if (inplace.value) steps.push(['Y'])
  return steps
})
const label = { F: '后处理 F', C: '下载 C', Y: '下载 Y' }
const done = id => finished.value.includes(id)
const blocked = i => i > 0 && !levels.value[i-1].every(done)
const free = computed(() => levels.value.every(level => level.every(done)))
const reason = computed(() => {
  if (free.value) return inplace.value
    ? 'Y 的下载已结束。这块空间先存 C，后存 Y，现在才可以另作他用。'
    : '旧乘积的所有读者都已结束。Y 在另一块空间里，可以继续下载。'
  if (fork.value) {
    if (done('F')) return '后处理已结束，下载流仍需读取 C。'
    if (done('C')) return '主机已有 C 的副本，计算流仍需读取设备上的 C。'
    return '两条流都只读 C，可以先完成其中任意一项。'
  }
  if (keep.value && !done('C')) return '需要交付旧乘积。下载结束前，F 不能覆盖 C。'
  if (done('F')) return '旧乘积已经用完，但同一地址现在保存着待下载的 Y。'
  return inplace.value ? 'F 可以读出每个元素后就地改写，接着还要下载 Y。'
    : '只返回 Y，设备上 C 的最后一个读者是 F。'
})
</script>

<template>
  <Diagram title="跟踪乘积 C 所在的那块设备存储">
    <div class="switches">
      <label><input type="checkbox" v-model="keep" @change="finished=[]">返回 C</label>
      <label><input type="checkbox" v-model="inplace" @change="finished=[]">Y 覆盖 C</label>
      <button type="button" @click="finished=[]">重新开始</button>
    </div>
    <span class="sub">点击任务，确认它已经完成。图中只列访问这块存储的任务。</span>
    <div class="graph">
      <div class="start">乘法完成 · C 可读</div>
      <div v-for="(level,i) in levels" :key="level.join('')">
        <svg v-if="fork" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true">
          <path d="M50 0V11H25V24 M50 11H75V24" />
        </svg>
        <div v-else class="stem"></div>
        <div :class="['stage', { fork }]">
          <button v-for="id in level" :key="id" type="button"
                  :disabled="done(id) || blocked(i)" :class="{ now:done(id) }"
                  @click="finished.push(id)">
            <span class="sub">{{ id==='F' ? '计算流' : '下载流' }}</span>
            <b>{{ label[id] }}</b>
            <span v-if="done(id)">第 {{ finished.indexOf(id)+1 }} 个完成</span>
            <span v-else>{{ blocked(i) ? '等待前驱' : '确认完成' }}</span>
          </button>
        </div>
      </div>
      <svg v-if="fork" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true">
        <path :class="{ reached: done('F') }" d="M25 0V12H50" />
        <path :class="{ reached: done('C') }" d="M75 0V12H50" />
        <path :class="{ reached: free }" d="M50 12V24" />
      </svg>
      <div v-else class="stem"></div>
      <div :class="['end',free ? 'mark' : 'alert']">{{ free ? '区间可复用' : '区间须保留' }}</div>
    </div>
    <div class="note" aria-live="polite">{{ reason }}</div>
  </Diagram>
</template>

<style scoped>
label { cursor:pointer; font-size:.93em; margin-right:6px }
input { accent-color:var(--art-accent) }
.graph { text-align:center; margin:14px auto; max-width:490px }
.start, .end { width:fit-content; padding:6px 14px; margin:auto; font-weight:600; border-radius:8px }
.start { background:var(--vp-c-bg); border:1px solid var(--art-line) }
svg { width:100%; height:24px; display:block; fill:none; stroke:var(--vp-c-text-3) }
path { vector-effect:non-scaling-stroke; stroke-width:1.5 }
.reached { stroke:var(--art-accent); stroke-width:2.5 }
.stem { height:18px; width:1.5px; background:var(--vp-c-text-3); margin:auto }
.stage { display:grid; grid-template-columns: minmax(0,1fr); justify-items:center }
.stage.fork { grid-template-columns:repeat(2,minmax(0,1fr)) }
.stage button { position:relative; display:grid; width:min(94%,210px); line-height:1.62; padding:7px 2px }
.stage button.now:disabled { opacity:1; cursor:default }
.stage button::before,.end::before { content:''; position:absolute; bottom:100%; left:50%;
  margin-left:-4px; border:4px solid transparent; border-top:6px solid var(--vp-c-text-3); border-bottom:0 }
.end { position:relative }
.end.mark::before { border-top-color:var(--art-accent) }
</style>
