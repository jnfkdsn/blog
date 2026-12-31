<script setup>
import { ref, computed } from 'vue'
import './circuit.css'
const dst = ref(3)
const we = ref(true)
const target = computed(() => we.value && dst.value !== 0 ? dst.value : null)
</script>

<template>
<figure class="ckt ports">
  <div class="top">读口固定，改变写口 <span class="small">沿前 r3 = 5，r7 = 2</span></div>
  <div class="bar">
    <span>dst</span>
    <button v-for="n in [3,7,0]" :key="n" :aria-pressed="dst===n" @click="dst=n">r{{n}}</button>
    <label><input type="checkbox" v-model="we">we = {{+we}}</label>
  </div>
  <svg viewBox="0 0 358 254" role="img" aria-label="寄存器堆向两个选择器提供全部字。src_a 和 src_b 独立选出加数，和送回阵列写数据端。we 和 dst 经译码控制写入哪一行。">
    <defs>
      <marker id="reg-r" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 8 4 0 8Z" fill="var(--sel)"/></marker>
      <marker id="reg-w" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 8 4 0 8Z" fill="currentColor"/></marker>
    </defs>
    <g class="bus" marker-end="url(#reg-r)">
      <path d="M113 68H164"/><path d="M113 149H164"/>
      <path d="M248 68H317V87"/><path d="M248 149H317V130"/>
      <path d="M337 129V235H97V171"/>
    </g>
    <g class="signal" marker-end="url(#reg-w)">
      <path d="M206 26V50"/><path d="M206 190V167"/>
      <path d="M54 44V54"/><path d="M54 201V171"/>
    </g>
    <g text-anchor="middle">
      <rect x="4" y="9" width="100" height="35" rx="6"/>
      <text x="54" y="32">上升沿 ↑</text>
      <rect x="4" y="55" width="109" height="115" rx="6"/>
      <text x="58" y="91">寄存器阵列</text>
      <text x="58" y="121" class="rd">r3 = 5</text>
      <text x="58" y="142" class="rd">r7 = 2</text>
      <text x="57" y="162" class="sub">写行　数据</text>

      <text x="139" y="60" class="sub">各字</text><text x="139" y="141" class="sub">各字</text>
      <rect x="165" y="51" width="83" height="34" rx="5"/><text x="206" y="73">读选择 A</text>
      <rect x="165" y="132" width="83" height="34" rx="5"/><text x="206" y="154">读选择 B</text>
      <text x="206" y="20">src_a = 3</text><text x="206" y="206">src_b = 7</text>
      <text class="rd" x="280" y="60">a = 5</text><text class="rd" x="270" y="144">b = 2</text>
      <rect x="282" y="88" width="70" height="41" rx="6"/><text x="317" y="114">加法器</text>
      <rect x="4" y="201" width="78" height="28" rx="5"/>
      <text x="43" y="220">写口译码</text><text x="31" y="191">{{target ? '行 '+target : '全关'}}</text>
      <text class="rd" x="238" y="228">写数据 = 7</text>
    </g>
    <path d="M43 237V230" class="signal" marker-end="url(#reg-w)"/>
    <text x="17" y="249" class="sub">we, dst</text>
  </svg>
  <figcaption class="answer" aria-live="polite">沿前读到的始终是 5 和 2。{{target ?
    '在上升沿把 7 写入 r'+target+'。沿后稳定下来，a = '+(target===3?7:5)+'，b = '+(target===7?7:2)+'。' :
    (we ? 'r0 固定为零，没有可写的行。' : '写使能为 0，没有任何一行接收这个和。')}}</figcaption>
</figure>
</template>

<style scoped>
.ports svg{display:block;max-width:470px;margin:auto}
.ports rect{fill:var(--vp-c-bg);stroke:var(--mute)}
.ports .bus,.ports .signal{fill:none;stroke:var(--sel);stroke-width:2.2}
.ports .signal{stroke:currentColor;stroke-width:1.6;stroke-dasharray:4 2}
.ports svg text{font-size:16px}
.ports .sub{font-size:14px}
.ports .rd{font-weight:600;fill:var(--sel)}
</style>
