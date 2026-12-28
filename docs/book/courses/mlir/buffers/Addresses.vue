<script setup>
import { ref, computed } from 'vue'
const i = ref(1), j = ref(2), mode = ref(0)
const options = [[8,2],[6,2],[8,1],[3,1]]
const data = [-77,-77,5,-77,6,-77,7,-77,-77,-77,8,-77,9,-77,10,-77]
const s = computed(() => options[mode.value])
const pos = computed(() => 2 + i.value*s.value[0] + j.value*s.value[1])
</script>

<template>
  <section class="bench" aria-label="从 D 的坐标找到实际读数">
    <strong>从 D 的坐标找到实际读数</strong>
    <div class="bar">行 <button v-for="r in [0,1]" :key="r" :aria-pressed="r===i" @click="i=r">{{r}}</button></div>
    <div class="bar">列 <button v-for="c in [0,1,2]" :key="c" :aria-pressed="c===j" @click="j=c">{{c}}</button></div>
    <div class="bar">步长 <button v-for="(pair,k) in options" :key="k" :aria-pressed="k===mode" @click="mode=k">{{ pair.join(', ') }}</button></div>
    <div class="memory mono">
      <div v-for="(n,k) in data" :key="k" :class="{lit:k===pos,gap:n===-77}">
        <small>{{k}}</small>{{n}}
      </div>
    </div>
    <div class="result" aria-live="polite">
      2 + {{i}} × {{s[0]}} + {{j}} × {{s[1]}} = {{pos}}<br>
      第 {{pos}} 格读到 <b>{{data[pos]}}</b>。原矩阵 D[{{i}},{{j}}] = {{5+3*i+j}}。
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.memory{display:grid;grid-template-columns:repeat(8,1fr);gap:4px}
.memory>div{background:var(--vp-c-bg);text-align:center;border-radius:6px;padding:.26rem 0}
.gap{color:var(--vp-c-text-2)}
.memory>div.lit{box-shadow:inset 0 0 0 2px var(--tone);color:var(--tone);font-weight:bold}
@media(max-width:600px){.memory{grid-template-columns:repeat(4,1fr)}}
</style>
