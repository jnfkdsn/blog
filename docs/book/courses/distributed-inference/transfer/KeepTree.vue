<script setup>
import "../experts/experts.css"
import { computed, ref } from "vue"
const pick = ref(0)
const labels = ["留 a b c","留 b c f","留 a e f","留 a b e f"]
const paths=[['abc',5],['ad',4],['ef',6]]
const kept=computed(()=>['abc','bcf','aef','abef'][pick.value])
const used=computed(()=>paths.map(([s])=>s.split('').filter((_,i)=>s.slice(0,i+1).split('').every(c=>kept.value.includes(c))).length))
const savings=computed(()=>used.value.reduce((v,n,i)=>v+n*paths[i][1],0))
</script>

<template>
  <figure class="di cp ep" data-demo="KeepTree">
    <div class="choose">
      <button v-for="(label,i) in labels" :key="label" :aria-pressed="pick===i" @click="pick=i">{{ label }}</button>
    </div>

    <div class="note">每行一类请求 · 同字母表示同一块</div>
    <template v-for="([path,n],j) in paths" :key="path">
      {{n}} 次 × 命中 {{used[j]}} 块
      <div class="cells">
        <div v-for="(c,i) in path.split('')" :key="c" :class="i<used[j]?'on':kept.includes(c)?'mark':''">{{c}} {{i<used[j]?'✓':kept.includes(c)?'×':'·'}}</div>
      </div>
    </template>
    <div class="readout" aria-live="polite">占 {{kept.length}} 个位置，节省 {{savings}} ms。</div>
    <figcaption>✓ 为可用前缀，× 为保留但缺少祖先，点表示未保留。最后一项放宽容量到四块。</figcaption>
  </figure>
</template>
