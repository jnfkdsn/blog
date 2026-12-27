<script setup>
import { ref, computed } from 'vue'
const left=ref(true),swapped=ref(false)
const t=computed(()=>left.value?[20,22]:[7,3])
const pair=computed(()=>swapped.value?t.value.slice().reverse():t.value)
</script>

<template>
  <section class="bench">
    <div class="bar"><button :aria-pressed="left" @click="left=true">真边</button><button :aria-pressed="!left" @click="left=false">假边</button><label><input v-model="swapped" type="checkbox">交换每次打包的分量</label></div>
    <small>进入 @route · 条件 / 包 / 标签</small>
    <div class="bar mono"><span>{{left?1:0}}</span><span class="pair">{{swapped?'22　20':'20　22'}}</span><span>5</span></div>
    <div class="mono">↓ {{left?'转交原包':'本地打包 (7,3)'}} → ^out</div>
    <div class="bar mono"><span class="pair">#0　#1<br>{{pair[0]}}　 {{pair[1]}}</span><span>#2<br>5</span></div>
    <small>返回 · 旧 %q 对应前两项，旧 %t 对应末项</small>
    <div aria-live="polite" class="result">返回差值 <b>{{pair[0]-pair[1]}}</b>，记录 [{{pair[0]+pair[1]}}, 5]。<br>{{swapped?'分组未变，第一项和第二项含义已换。':'按原约定投影。'}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
span{padding:.4rem .65rem;background:var(--vp-c-bg);border-radius:6px;text-align:center}.pair{border:1px solid var(--tone);color:var(--tone)}
</style>
