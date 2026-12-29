<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const trans=ref(true),steps=ref(3)
const history=computed(()=>{
  const a=[1,2,3,4]
  return a.map((_,k)=>{
    const src=trans.value?[0,2,1,3][k]:k
    const old=a[src]
    a[k]=old+10
    return {src,old,data:[...a]}
  })
})
</script>

<template>
  <Panel title="逐步覆盖同一块底层数组">
    <div class="switches">
      <button :aria-pressed="!trans" @click="trans=false">同一视图</button>
      <button :aria-pressed="trans" @click="trans=true">读转置视图</button>
    </div>
    <div class="rail">步数
      <button v-for="i in [0,1,2,3,4]" :key="i" :aria-pressed="i===steps" @click="steps=i">{{i}}</button>
    </div>
    <div class="boxes" style="--cols:4">
      <span class="node" v-for="(v,i) in (steps?history[steps-1].data:[1,2,3,4])" :key="i" :class="{now:i===steps-1,alert:v===23}">
        <small class="sub">位置 {{i}}</small>{{v}}
      </span>
    </div>
    <div class="note" aria-live="polite">
      <template v-if="steps">第 {{steps}} 步从位置 {{history[steps-1].src}} 读到 {{history[steps-1].old}}，加 10 后写入位置 {{steps-1}}。{{trans&&steps>=3?'位置 1 的旧值 2 已在第 2 步被覆盖。':''}}</template>
      <template v-else>数组尚未写入。先看第 2 步，再看第 3 步。</template>
    </div>
  </Panel>
</template>
