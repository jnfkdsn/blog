<script setup>
import {ref,computed} from 'vue'
const a=[[1,2],[3,4]], b=[[2,0,-1],[1,3,2]], init=[[5,6,7],[8,9,10]]
const k=ref(2), row=ref(1), col=ref(0)
const i0=computed(()=>init[row.value][col.value])
const sum=(i,j)=>init[i][j]+a[i].slice(0,k.value).reduce((s,x,t)=>s+x*b[t][j],0)
</script>
<template>
  <section class="bench" aria-label="收缩坐标和部分和">
    <div class="bar">K
      <button v-for="n in [0,1,2]" :key="n" :aria-pressed="n===k" @click="k=n">{{n}}</button>
    </div>
    <div class="flow">
      <div>
        <small>A · 2 × {{k}} · 取第 {{row}} 行</small>
        <div v-if="!k" class="empty">没有列</div>
        <div v-for="(r,i) in a" v-else :key="i" class="line">
          <span v-for="(x,j) in r.slice(0,k)" :key="j" :class="{hot:i===row}">{{x}}</span>
        </div>
      </div>
      <div>
        <small>B · {{k}} × 3 · 取第 {{col}} 列</small>
        <div v-if="!k" class="empty">没有行</div>
        <div v-for="(r,i) in b.slice(0,k)" v-else :key="i" class="line">
          <span v-for="(x,j) in r" :key="j" :class="{hot:j===col}">{{x}}</span>
        </div>
      </div>
    </div>
    <small>点选结果 C 的任一格，查看初值与每一步乘加</small>
    <div v-for="(r,i) in init" :key="i" class="line">
      <button v-for="(x,j) in r" :key="j" :aria-pressed="row===i&&col===j" @click="row=i;col=j">{{sum(i,j)}}</button>
    </div>
    <div class="result mono" aria-live="polite">
      <div>D[{{row}},{{col}}] = {{i0}}</div>
      <div v-if="!k">不进入归约，结果为 {{i0}}</div>
      <div v-for="(x,t) in a[row].slice(0,k)" :key="t">
        k={{t}}　{{i0+(t ? a[row][0]*b[0][col] : 0)}} + {{x}} × {{b[t][col] < 0 ? '('+b[t][col]+')' : b[t][col]}} = <b>{{i0+(t ? a[row][0]*b[0][col] : 0)+x*b[t][col]}}</b>
      </div>
    </div>
  </section>
</template>
<style scoped>
@import '../rewriting/workbench.css';
.line {display:flex;gap:.35rem;margin:.35rem 0}
.line>* {flex:1;text-align:center;justify-content:center}
.line span,.empty {border-radius:6px;padding:.12rem;background:var(--vp-c-bg-soft)}
.line .hot,.line button[aria-pressed=true]{background:var(--vp-c-brand-soft);color:var(--tone);font-weight:700}
.empty {margin-top:.4rem;text-align:center}
</style>
