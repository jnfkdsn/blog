<script setup>
import { computed, ref } from 'vue'
const fused = ref(true)
const ops = computed(() => [
  ...(fused.value ? [['imull $4, b, %eax', '读 b，乘 4']] : [['movl b, %eax', '先读 b'], ['imull $4, %eax', '再乘 4']]),
  ['addl a, %eax', '加上 a'], ['subl c, %eax', '减去 c']
])
</script>

<template>
  <figure class="tiles">
    <div role="group" aria-label="乘法的源操作数">
      <button v-for="(name,i) of ['直接读内存','先装入寄存器']" :key="name" type="button"
        :aria-pressed="fused === (i===0)" @click="fused=i===0">{{ name }}</button>
    </div>
    <div class="layout">
      <svg viewBox="0 0 264 202" role="img" :aria-label="fused ?
          '乘法同时覆盖 b 和 4，加法覆盖 a，减法覆盖 c' : 'b 先单独装入，乘法覆盖 4，加法覆盖 a，减法覆盖 c'">
        <path class="line" d="M137 24L66 86 32 144 M66 86L121 144 80 182 M121 144L168 182 M137 24L209 86"/>
        <path class="tile top" d="M137 24L209 86"/>
        <path class="tile middle" d="M66 86L32 144"/>
        <path class="tile bottom" :d="(fused?'M80 182L':'M')+'121 144L168 182'"/>
        <circle v-if="!fused" cx="80" cy="182" r="17" class="load"/>
        <g class="sym">
          <text x="137" y="24">−</text><text x="209" y="86">c</text>
          <text x="66" y="86">+</text><text x="32" y="144">a</text>
          <text x="121" y="144">×</text><text x="80" y="182">b</text><text x="168" y="182">4</text>
        </g>
        <g class="num"><text x="200" y="30">{{ ops.length }}</text><text x="25" y="86">{{ ops.length-1 }}</text>
          <text x="159" y="132">{{ fused ? 1 : 2 }}</text><text v-if="!fused" x="45" y="188">1</text></g>
      </svg>
      <div aria-live="polite">
        <strong>{{ ops.length }} 条数据指令</strong>
        <div class="ins" v-for="([op,what],i) in ops" :key="op">
          <b>{{ i+1 }}</b><span>{{ what }}<br><samp>{{ op }}</samp></span>
        </div>
      </div>
    </div>
    <figcaption>每个色块对应一条指令。沿编号从乘法读到根，前一步留在 %eax 的结果由下一步接着用。</figcaption>
  </figure>
</template>

<style scoped>
.tiles{border:1px solid var(--vp-c-divider);border-radius:12px;padding:12px;margin:1.4rem 0;font-size:14px;line-height:1.55}
button{padding:5px 9px;border-radius:6px;border:1px solid var(--vp-c-divider);margin-right:5px;font:inherit}
button[aria-pressed=true]{color:var(--vp-c-brand-1);background:var(--vp-c-brand-soft)}
.layout{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,225px),1fr));align-items:center;gap:12px;margin:12px 0}
svg{width:100%;max-width:310px;justify-self:center}
.line{stroke:currentColor;stroke-width:1.6;fill:none}
.tile{stroke-width:35;stroke-linecap:round;stroke-linejoin:round;fill:none}
.top{stroke:#f7cd85}.middle{stroke:#b9d3ff}.bottom{stroke:#82debd}.load{fill:#edbed9}
text{text-anchor:middle;dominant-baseline:central;font:600 18px var(--vp-font-family-mono);fill:#162433}
.num text{font-size:15px;fill:currentColor}
.ins{display:flex;gap:10px;margin-top:7px}.ins b{color:var(--vp-c-brand-1)}
samp{font-size:13px;color:var(--vp-c-text-2)}figcaption{color:var(--vp-c-text-2);border-top:1px solid var(--vp-c-divider);padding-top:8px}
</style>
