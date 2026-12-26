<script setup>
import { ref, computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const start=ref(2), width=ref(4)
const hit = i => i>=start.value && i<start.value+width.value
const same=computed(()=>start.value===0 && width.value===4)
const bytes=computed(()=>Array.from({length:4},(_,i)=>hit(i)?'FF':String(i+1).repeat(2)).reverse().join(''))
</script>
<template>
  <StudyFigure label="同一分配中的四字节读取与一次覆盖写">
    <div class="controls">写起点
      <button v-for="i in [0,1,2,3,4]" :key="i" :aria-pressed="start===i" @click="start=i">{{ i }}</button>
    </div>
    <div class="controls">写宽度
      <button v-for="n in [1,2,4]" :key="n" :aria-pressed="width===n" @click="width=n">{{ n }} B</button>
    </div>
    <div class="strip mono">
      <small v-for="i in 8" :key="i">{{ i-1 }}</small>
      <span v-for="i in 8" :key="i" :class="{read:i<=4,write:hit(i-1)}">{{hit(i-1)?'FF':String(i).repeat(2)}}</span>
    </div>
    <div class="hint">低址在左。下划线标出读范围，色块标出被写成 FF 的字节。</div>
    <div class="sheet" aria-live="polite">
      读取结果 <b class="mono">0x{{ bytes }}</b><br>
      <span class="value">{{start===4?'NoAlias':start===0?'MustAlias':'PartialAlias'}}</span>
      · {{same?'整次写入恰好覆盖读取':start===4?'读数未变':'读数还有一部分来自原来的字节'}}
    </div>
  </StudyFigure>
</template>
<style scoped>
.strip{display:grid;grid-template-columns:repeat(8,1fr);text-align:center;gap:3px}
.strip small{color:var(--muted)}
.strip span{padding:7px 0;background:var(--vp-c-bg);border-bottom:3px solid transparent}
.strip span.read{border-color:var(--vp-c-text-1)}
.strip span.write{color:var(--ink);background:var(--wash);font-weight:bold}
.sheet{margin-top:11px}
</style>
