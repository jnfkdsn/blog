<script setup>
import { computed, ref } from 'vue'
const mode = ref(1)
const systems = ['两个终点','统一到 S','允许来回']
const turns = ref(0)
const states = computed(() => {
  const k = turns.value
  if (!k) return ['A','A']
  if (mode.value === 0) return ['M','S']
  if (mode.value === 1) return [k===1?'M':'S','S']
  return k % 2 ? ['M','S'] : ['S','M']
})
const detail = computed(() => [
  'M 和 S 都不能再改写，两路各自停下。',
  '左路可以继续到 S，右路用零步就到 S。',
  'M 和 S 都能到 S，但谁也停不下来。两路可以走不同步数来汇合。'
][mode.value])
</script>

<template>
<div class="bench">
    <div class="bar"><button v-for="(s,i) of systems" :key="s" :aria-pressed="mode===i" @click="mode=i; turns=0">{{s}}</button></div>
    <div class="mono">A → M　 A → S <span v-if="mode">　M → S</span><span v-if="mode===2">　 S → M</span></div>
    <div class="flow" aria-live="polite">
      <div v-for="(x,i) of states" :key="i"><small>首步选 {{i?'S':'M'}}</small>
        <b>{{x}}</b>　{{x==='A'?'可分叉': mode===2 || (mode===1 && x==='M')?'可继续':'正规形'}}
      </div>
    </div>
    <div class="bar"><button @click="turns++">各走一步，已停则留在原处</button>
      <button @click="turns=0">复位</button>已推进 {{turns}} 轮</div>
    <div class="result">{{detail}}</div>
  </div>
</template>

<style scoped>
@import './workbench.css';

</style>
