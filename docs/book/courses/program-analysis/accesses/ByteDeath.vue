<script setup>
import { computed, ref } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const upper=ref(false), fail=ref(false)
const paths=computed(()=>[
 {label:'经 L 和 U 到返回',bytes:upper.value?['11','11','22','22']:['11','11','33','44'],live:upper.value?4:2},
 {label:fail.value?'经 F 提前失败':'经 F 到返回',bytes:fail.value?['11','22','33','44']:['00','00','00','00'],live:fail.value?0:4}
])
</script>
<template>
<StudyFigure label="哪些旧字节能留到出口">
  <div class="controls">U
    <button :aria-pressed="!upper" @click="upper=false">跳过高两字节</button>
    <button :aria-pressed="upper" @click="upper=true">写高两字节</button>
  </div>
  <div class="controls">F
    <button :aria-pressed="!fail" @click="fail=false">写满后返回</button>
    <button :aria-pressed="fail" @click="fail=true">写前失败</button>
  </div>
  <div aria-live="polite">
    <div class="sheet">
      <div class="line">A 写完 <b class="mono">11　22　33　44</b></div>
      <div v-for="p in paths" :key="p.label" class="path">
        {{p.label}}
        <div class="band mono">
          <span v-for="(b,i) in p.bytes" :key="i" :class="{active:i>=p.live}">{{ b }}<small>{{i>=p.live?'旧':'新'}}</small></span>
        </div>
      </div>
    </div>
    <div class="hint">小端序，从偏移 0 到 3。标记看字节的来源，即使新写入的数值碰巧相同也算新。</div>
    <b class="value">{{upper&&!fail?'两条路都覆盖全部字节，可以删除 A。':fail?'失败时仍能观察 A 写入的四字节。':'偏移 2、3 仍来自 A，不能删除。'}}</b>
  </div>
</StudyFigure>
</template>
<style scoped>
.band{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;text-align:center}
.band span{border:1px solid var(--line);border-radius:5px;padding:5px 0}
.band small{display:block}
.line{display:flex;justify-content:space-between;flex-wrap:wrap}
.path{margin-top:8px}
</style>
