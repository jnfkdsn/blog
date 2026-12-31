<script setup>
import {ref, computed} from 'vue'
import '../circuits/circuit.css'
const address=ref(11)
const bits=i=>i.toString(2).padStart(4,'0')
const word=i=>bits((3+7*i)%16)
const row=computed(()=>address.value>>1)
</script>
<template>
<figure class="ckt read-array">
  <div class="top"><span>8 行 × 8 位</span><span>每次交付 4 位</span></div>
  <div class="bar"><label>字地址 {{address}}<input type="range" min="0" max="15" v-model.number="address"></label>
    <span class="mono"><strong>{{bits(address).slice(0,3)}}</strong> │ {{address%2}}</span>
  </div>
  <div class="array">
    <small>行</small><span>前四列</span><span>后四列</span>
    <template v-for="r in 8" :key="r">
      <b :class="{selected:row===r-1}">{{r-1}}</b>
      <button v-for="i in [2*r-2,2*r-1]" :key="i" :class="{live:row===r-1}" :aria-pressed="address===i"
       :aria-label="'选中字地址 '+i" @click="address=i">{{word(i)}}</button>
    </template>
    <small>列选</small><b v-for="k in [0,1]" :key="k">{{address%2===k?'↓ 接通':'阻断'}}</b>
  </div>
  <div class="answer" aria-live="polite">第 {{row}} 行同时给出 <span class="mono">{{word(2*row)}} {{word(2*row+1)}}</span>。末位 {{address%2}} 选出 <strong class="mono">{{word(address)}}</strong>。</div>
</figure>
</template>
<style scoped>
.array{display:grid;grid-template-columns:2.3rem 1fr 1fr;gap:4px;text-align:center;align-items:center}
.array button{letter-spacing:.36em;font-family:var(--vp-font-family-mono);padding:2px 0 2px .36em}
.array .live{border-color:var(--sel);border-width:2px}
.array .selected{background:var(--sel);color:var(--vp-c-bg);border-radius:1rem}
</style>
