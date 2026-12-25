<script setup lang="ts">
import {ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const split=ref(true)
</script>
<template>
  <StudyFigure label="两次赋值 · 哪些 x 与 y 可以配成一对">
    <div class="controls">
      <button :aria-pressed="!split" @click="split=false">保留原配对</button>
      <button :aria-pressed="split" @click="split=true">分开记 x、y</button>
    </div>
    <div class="grid">
      <span></span><b>y = 1</b><b>y = 2</b>
      <template v-for="x in [1,2]" :key="x">
        <b>x = {{x}}</b>
        <div v-for="y in [1,2]" :key="y" class="sheet" :class="x!==y?'active':split?'extra':''">
          <template v-if="x!==y || split">
            <span>{{x===y?'额外配对':x===1?'来自 L':'来自 R'}}</span>
            <strong>{{x}} + {{y}} = {{x+y}}</strong>
          </template>
          <template v-else>无此配对</template>
        </div>
      </template>
    </div>
    <div class="hint" aria-live="polite">允许的和　<b class="value">{{split ? '{2, 3, 4}' : '{3}'}}</b>　两个变量各自的值集始终是 {1, 2}。</div>
  </StudyFigure>
</template>
<style scoped>
.grid{display:grid;grid-template-columns:auto 1fr 1fr;gap:7px;align-items:center;text-align:center}
.grid .sheet{display:flex;flex-direction:column;justify-content:center;min-height:82px;padding:4px;color:var(--muted)}
.grid .sheet.active{color:var(--ink)}
.grid .sheet.extra{color:var(--accent);border:1px dashed currentColor}
</style>
