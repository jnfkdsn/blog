<script setup lang="ts">
import {computed,ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const join=ref(false),split=ref(true),max=ref(true)
const x=computed(()=>max.value?2147483647:8)
const fail=computed(()=>max.value && (join.value || !split.value))
const steps=computed(()=>['R　记录 '+x.value,
  ...(!split.value ? ['R　检查加法'] : []),
  ...(!split.value && fail.value ? [] : ['分支　去 '+(join.value ? 'J' : 'Z')]),
  ...(split.value && join.value ? ['R_J　检查加法'] : []),
  ...(fail.value ? ['溢出'] : join.value ? ['J　记录 2','返回 9'] : ['Z　返回 −1'])])
</script>
<template>
<StudyFigure label="R 的两条出边 · 改变加法所覆盖的路径">
  <div class="controls">
    <button :aria-pressed="split" @click="split=true">只在 R_J 补算</button>
    <button :aria-pressed="!split" @click="split=false">在 R 末尾补算</button>
  </div>
  <div class="fork">
    <div class="sheet active">R　调用{{split?'':' → 加法'}}</div>
    <div class="arrows">↙　　　　　　　↘</div>
    <div class="branches">
      <button :aria-pressed="join" @click="join=true">{{split?'R_J 加法 → ':''}}J</button>
      <button :aria-pressed="!join" @click="join=false">旁路 Z</button>
    </div>
  </div>
  <div class="controls">
    <button :aria-pressed="max" @click="max=true">x 为最大整数</button>
    <button :aria-pressed="!max" @click="max=false">x = 8</button>
  </div>
  <div class="sheet" aria-live="polite">
    <div v-for="(s,i) in steps" :key="i">{{i+1}}　{{s}}</div>
    <strong :class="{'value':split || join}">{{join?'这条路本来就要算。':split?'旁路不执行加法。':fail?'原本可以返回，现在提前失败。':'返回相同，但多算了一次。'}}</strong>
  </div>
  <div class="hint">选择 J 或旁路 Z 可以改变条件 d。若加法先失败，程序就执行不到这次分支。</div>
</StudyFigure>
</template>
<style scoped>
.fork{text-align:center}.branches{display:grid;grid-template-columns:1fr 1fr;gap:9px}
.arrows{font-size:19px;color:var(--muted)}
</style>
