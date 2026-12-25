<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const focus=ref(3)
const parent=[-1,0,0,1,1,3], words=[7,29,13,17,5,2]
const paths=[]
for (const [i,p] of parent.entries()) paths.push([...(paths[p]||[]),i])
const path=computed(()=>paths[focus.value])
</script>

<template>
  <figure class="restore-fig">
    <strong>选择查询行，查看这条路径上的键</strong>
    <div class="opts"><button v-for="(t,i) in words" :key="i" :aria-pressed="focus===i" @click="focus=i">行 {{i}} · {{t}}</button></div>
    <div class="cells"><small>键</small><b v-for="(_,i) in words" :key="i">{{i}}</b></div>
    <div v-for="(p,i) in paths" :key="i" class="cells">
      <b :class="focus===i?'gold':''">{{i}}</b>
      <span v-for="(_,j) in words" :key="j" :class="p.includes(j)?(i===focus?'teal':'blue'):''">{{ p.includes(j)?words[j]:'·' }}</span>
    </div>
    <div class="note" aria-live="polite">行 {{focus}} 在位置 {{path.length+1}}，读到 2、5 和 {{path.map(i=>words[i]).join('、')}}。</div>
    <figcaption>左列为查询行，顶行为键所在行。格中是可见的词元编号。比较行 1 和行 2，两者位置相同，祖先之外互不可见。</figcaption>
  </figure>
</template>
