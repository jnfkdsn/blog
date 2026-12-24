<script setup>
import {computed, ref} from 'vue'
import Panel from './StorageFigure.vue'

const x = [8,4,8,9,4,7,8]
const initial = [1,0,1,1,0,0,1]
const mask = ref(initial.slice())
const p = computed(() => {
  const prefix = [0]
  mask.value.forEach(bit => prefix.push(prefix.at(-1) + bit))
  return prefix
})
const selected = computed(() => x.map((_,i)=>i).filter(i=>mask.value[i]))
</script>

<template>
  <Panel>
    <strong>切换标记，观察前缀和目的位置</strong>
    <div class="grid prefix"><span>来源</span><span v-for="(_,i) in x" :key="i">{{i}}</span></div>
    <div class="grid prefix"><span>值</span><span v-for="(v,i) in x" :key="i">{{v}}</span></div>
    <div class="grid prefix"><span>标记</span>
      <button v-for="(bit,i) in mask" :key="i" :aria-label="'选中来源 '+i" :aria-pressed="!!bit" @click="mask[i]=1-bit">{{bit}}</button>
    </div>
    <div class="grid prefix"><span>前缀</span><span v-for="(_,i) in x" :key="i">{{p[i]}}</span></div>
    <div class="grid prefix"><span>写到</span>
      <span v-for="(bit,i) in mask" :key="i" :class="{selected:bit}">{{bit?p[i]:'·'}}</span>
    </div>
    <div class="note" aria-live="polite">
      总长度 p₇ = {{p[7]}}。{{selected.length?'按输出下标从小到大读':'没有写入。'}}
      <div class="records">
        <span v-for="(i,j) in selected" :key="i">{{j}} → ({{i}}, {{x[i]}})</span>
      </div>
    </div>
    <div class="controls">
      <button @click="mask=initial.slice()">原例</button>
      <button @click="mask=mask.map(()=>0)">全不选</button>
      <button @click="mask=mask.map(()=>1)">全选</button>
    </div>
  </Panel>
</template>
<style scoped>
.prefix{grid-template-columns:2.7em repeat(7,minmax(0,1fr))}
.prefix button[aria-pressed=true]{border-color:currentColor;background:var(--soft);color:var(--accent)}
.records{display:grid;grid-template-columns:repeat(auto-fit,minmax(98px,1fr));gap:4px;margin-top:5px}
.records span{background:var(--paper);border-radius:4px;padding:3px 6px}
</style>
