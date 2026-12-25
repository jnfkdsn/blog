<script setup lang="ts">
import {ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const mode=ref(0)
const after=ref(true)
</script>
<template>
  <StudyFigure label="写入来源 · 只改变允许的入口">
    <div class="controls">
      <b>输入 b</b>
      <button v-for="(label,i) in ['仅真','仅假','两者']" :key="i" :aria-pressed="mode===i" @click="mode=i">{{label}}</button>
    </div>
    <div class="branches">
      <div v-for="i in [0,1]" :key="i" class="sheet" :class="mode===1-i?'quiet':'active'">
        {{i===0?'真 → L':'假 → R'}}<br/>{{i===0?'dL':'dR'}}　x = 7
      </div>
    </div>
    <div class="controls">
      <b>观察</b>
      <button :aria-pressed="!after" @click="after=false">J.0 覆盖前</button>
      <button :aria-pressed="after" @click="after=true">J.1 覆盖后</button>
    </div>
    <div class="sheet" aria-live="polite">
      <div>当前环境</div>
      <div v-if="!after && mode!==1" class="mono">b = true, x = 7</div>
      <div v-if="after || mode!==0" class="mono">b = false, x = 7</div>
      <div class="origin">x 可能来自　<b class="value">{{['{dL}', '{dR}', '{dL, dR}'][mode]}}</b></div>
    </div>
  </StudyFigure>
</template>
<style scoped>
.branches{display:grid;grid-template-columns:1fr 1fr;gap:9px;text-align:center}
.quiet{color:var(--muted);border-style:dashed!important}
.origin{border-top:1px solid var(--line);padding-top:9px;margin-top:9px}
</style>
