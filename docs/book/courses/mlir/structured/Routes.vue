<script setup>
import {ref} from 'vue'
const both=ref(true)
</script>
<template>
  <section class="bench" aria-label="加偏置前后两个结果的使用者">
    <div class="bar">
      <button :aria-pressed="!both" @click="both=false">@last</button>
      <button :aria-pressed="both" @click="both=true">@both</button>
    </div>
    <div class="path">
      <div class="box">lesson.matmul_bias<small>A、B、初值 D 与偏置 b</small></div>
      <div class="down">↓　检查 M、K、N</div>
      <div class="box">linalg.matmul<small>A × B 累加到 D</small></div>
      <div class="value">↓　C</div>
      <div class="paths">
        <div class="left" :class="{keep:both}">
          <div class="wire"></div>
          <span>{{both?'↓ 保留 C':'无需交付 C'}}</span>
        </div>
        <div>
          <div class="box">linalg.generic<small>按列加 b</small></div>
          <div class="value">↓　Z</div>
        </div>
      </div>
      <div class="box end" aria-live="polite">{{both?'return C, Z':'return Z'}}</div>
    </div>
    <small class="result">{{both?'C 既给加法使用，也要原样返回。':'C 给加法使用，调用者只观察 Z。'}}　计算结果还要按约定保护输入。</small>
  </section>
</template>
<style scoped>
@import '../rewriting/workbench.css';
.path {max-width:26rem;text-align:center;margin:0 auto}
.box {padding:.55rem .25rem;border:1px solid var(--vp-c-divider);border-radius:8px;background:var(--vp-c-bg)}
.bar {justify-content:center}
.paths {display:grid;grid-template-columns:2fr 3fr;gap:.4rem}
.down,.value {padding:.4rem 0}
.value,.keep span,.end {color:var(--tone);font-weight:650}
.left {display:flex;flex-direction:column;font-size:.88rem;color:var(--vp-c-text-2);padding-bottom:.38rem}
.wire {flex:1;margin:0 auto}
.keep .wire {border-left:2px solid var(--tone)}
.end {border-color:var(--tone)}
</style>
