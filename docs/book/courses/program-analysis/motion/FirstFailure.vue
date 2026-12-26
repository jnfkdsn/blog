<script setup lang="ts">
import {computed, ref} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const n=ref(1), overflow=ref(false)
const kind=computed(()=>overflow.value?'加一溢出':'地址越界')
const guard=computed(()=>n.value?'0 < 1，进入':'0 < 0，离开')
const source=computed(()=>n.value?[guard.value,'记录 0',kind.value]:[guard.value,'返回 0'])
const target=computed(()=>[kind.value])
</script>
<template>
<StudyFigure label="失败以前，程序已经做了什么">
  <div class="controls">
    <button v-for="i in [0,1]" :key="i" :aria-pressed="n===i" @click="n=i">n = {{i}}</button>
  </div>
  <div class="controls">
    <button :aria-pressed="!overflow" @click="overflow=false">a 为空</button>
    <button :aria-pressed="overflow" @click="overflow=true">x 为最大整数</button>
  </div>
  <div class="lanes" aria-live="polite">
    <section v-for="(list,i) in [source,target]" :key="i">
      <b>{{i?'提前到预头':'原程序'}}</b>
      <div class="sheet" v-for="s in list" :key="s" :class="{active:s===kind}">{{s}}</div>
      <div class="hint">日志 {{i===0 && n?'[0]':'[ ]'}}</div>
    </section>
  </div>
  <div class="value">{{n?'都失败，只有原程序留下调用。':'原程序返回，提前检查却失败。'}}</div>
</StudyFigure>
</template>
<style scoped>
.lanes{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px}
.lanes .sheet{padding:7px 5px;margin:5px 0;text-align:center}
.lanes section{border-left:2px solid var(--line);padding-left:8px}
</style>
