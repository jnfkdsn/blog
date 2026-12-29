<script setup>
import { ref } from 'vue'
import './schedule.css'

const phase = ref(0)
const query = ref(32)
const names = ['调度后', '本层写入', 'Y 读取']
const pages = [
  { id: 1, writer: 'X', slot: '16–31', range: '0–15' },
  { id: 2, writer: 'X', slot: '32–47', range: '16–31' },
  { id: 3, writer: 'X', slot: '48', range: '32' },
  { id: 4, writer: 'Y', slot: '64–66', range: '32–34' },
]
function state(page) {
  if (phase.value === 0) return page.id <= 2 ? 'X、Y 共用' : page.writer + ' 私有'
  if (phase.value === 1) return page.writer + ' 写槽 ' + page.slot
  if (page.id === 3) return '不在 Y 的块表'
  return 'Y 读位置 ' + (page.id === 4 ? (query.value === 32 ? '32' : '32–' + query.value) : page.range)
}
</script>
<template>
  <figure class="ve" aria-label="同一批中，两个请求共用将由 X 写入的前两页">
    <div class="controls">
      <button v-for="(name,i) in names" :key="name" type="button" :aria-pressed="phase===i" @click="phase=i">{{name}}</button>
    </div>
    <div class="subtitle"><span class="extra">Y · 批内行 0–2</span><span class="focus">X · 批内行 3–35</span></div>
    <div class="strip" aria-hidden="true"><span class="accent" style="flex:3"></span><span class="solid" style="flex:33"></span></div>
    <div class="track"><b>块表</b><span>Y [1, 2, 4]</span><span>X [1, 2, 3]</span></div>
    <label v-if="phase===2">Y 的查询位置 {{query}}
      <input v-model.number="query" type="range" min="32" max="34" />
    </label>
    <div class="pair" aria-live="polite">
      <div v-for="page in pages" :key="page.id" class="box">
        <b>页 {{page.id}}</b><br>
        <span :class="phase===2 ? (page.id===3?'dim':'label') : phase===1 ? (page.writer==='Y'?'extra':'focus') : ''">{{state(page)}}</span>
      </div>
    </div>
    <figcaption v-if="phase===0">池原本为空。X 先取得三页，Y 只需再申请页 4。已分配四页，只有页 1、2 登记了缓存键。模型尚未执行。</figcaption>
    <figcaption v-else-if="phase===1">同一层内，36 行 K/V 按槽号写入。共享的两个整页只由 X 写一次。</figcaption>
    <figcaption v-else>页 4 已写到位置 34。因果掩码使这条查询能看到 Y 的位置 0–{{query}}，共 {{query+1}} 项。</figcaption>
  </figure>
</template>
