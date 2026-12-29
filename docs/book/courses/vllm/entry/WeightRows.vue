<script setup>
import { ref, computed } from 'vue'
import './entry.css'
const pick = ref(1)
const parts = ['Q','K','V']
const starts = [0,2048,3072,4096]
const range = computed(()=> '['+starts[pick.value]+', '+starts[pick.value+1]+')')
</script>

<template>
  <figure class="ve" aria-label="联合投影权重的行与输出列一一对应">
    <div class="controls">
      <button v-for="(p,i) in parts" :key="p" type="button" :aria-pressed="i===pick" @click="pick=i">{{ p.toLowerCase() }}_proj</button>
    </div>
    <div class="mathrow">
      <div><b>联合权重 W</b><div class="vertical">
        <div v-for="(p,i) in parts" :key="p" :class="{tint:i===pick}">{{ p }} · {{ starts[i+1]-starts[i] }} 行</div>
      </div><div class="dim">4096 行 × 2048 列</div></div>
      <div class="arrow">X Wᵀ →</div>
      <div><b>输出的一行</b><div class="horizontal">
        <div v-for="(p,i) in parts" :key="p" :class="{tint:i===pick}">{{ p }}</div>
      </div><div class="dim">共 4096 列</div></div>
    </div>
    <figcaption aria-live="polite">{{ parts[pick] }} 的权重从第 {{ starts[pick] }} 行开始。W 的行区间 {{ range }} 经转置和矩阵乘法，对应每个输入位置输出的列区间 {{ range }}。</figcaption>
  </figure>
</template>

<style scoped>
.mathrow { display:grid; gap:10px; grid-template-columns: 1fr auto 1.35fr; align-items:center; text-align:center; }
.vertical,.horizontal { display:grid; margin:5px 0; gap:3px; background:var(--panel); border-radius:7px; overflow:hidden; }
.vertical { grid-template-rows:2fr 1fr 1fr; }
.horizontal { grid-template-columns:2fr 1fr 1fr; }
.vertical div,.horizontal div { display:grid; place-items:center; min-height:34px; border:1px solid var(--edge); border-radius:6px; }
.mathrow .tint { font-weight:700; border-color:currentColor; }
@media(max-width:510px){ .mathrow { grid-template-columns:1fr; } .arrow { font-size:0; } .arrow::after { content:'X Wᵀ ↓'; font-size:14px; } }
</style>
