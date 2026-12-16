<script setup>
import { ref, computed } from 'vue'
import './panels.css'
const intensity = ref(10)
const speed = computed(()=>Math.min(100, 2*intensity.value))
const x = i => 48 + 288*Math.log10(i)/3
const y = s => 177 - 140*Math.log10(s)/2
</script>

<template>
  <figure class="perf roofline">
    <div class="sheet">
      <div class="line"><b>计算速率上限</b><output aria-live="polite">{{speed}} TFLOP/s</output></div>
      <svg viewBox="0 0 355 216" role="img" :aria-label="'强度 '+intensity+'，上限 '+speed+'，机器平衡点 50'">
        <text x="6" y="16">TFLOP/s</text>
        <g v-for="v in [1,10,100]" :key="'y'+v">
          <path :d="'M48 '+y(v)+'H336'" class="guide"/>
          <text x="39" :y="y(v)+4" text-anchor="end">{{v}}</text>
        </g>
        <g v-for="v in [1,10,50,100,1000]" :key="v">
          <path :d="'M'+x(v)+' 37 V177'" class="guide"/>
          <text :x="x(v)" y="192" text-anchor="middle">{{v}}</text>
        </g>
        <text x="336" y="213" text-anchor="end">FLOP / 字节</text>
        <path :d="'M48 '+y(2)+' L'+x(50)+' 37 H336'" class="limit"/>
        <text x="279" y="27" text-anchor="middle">算力上限</text>
        <text x="74" y="92" transform="rotate(-36 74 92)">带宽上限</text>
        <path :d="'M'+x(intensity)+' 177 V'+y(speed)+' H48'" class="mark"/>
        <circle :cx="x(intensity)" :cy="y(speed)" r="5"/>
      </svg>
      <label class="line">强度 {{intensity}} FLOP/字节
        <input aria-label="运算强度" type="range" min="1" max="200" v-model.number="intensity">
      </label>
      <div class="opts">
        <button v-for="v in [1,10,50,100,200]" :key="v" type="button" :aria-pressed="v===intensity" @click="intensity=v">{{v}}</button>
      </div>
      <div class="note">完成 1 TFLOP 的运算至少需要 10 ms。按此强度传输数据至少需要 {{+(500/intensity).toFixed(2)}} ms。{{intensity===50?'两者相等。':intensity<50?'传输耗时的下界更大。':'算术耗时的下界更大。'}}</div>
    </div>
    <figcaption>两轴均为对数刻度。按钮和滑块都按 FLOP/字节设置强度，圆点沿理论上限移动。机器参数保持不变。</figcaption>
  </figure>
</template>
<style scoped>
svg{display:block;width:100%;max-width:510px;margin:8px auto 18px}
text{fill:var(--vp-c-text-2);font-size:12px}
path{fill:none}
.guide{stroke:var(--vp-c-divider)}
.limit{stroke:var(--vp-c-brand-1);stroke-width:3}
.mark{stroke:#cf8727;stroke-width:1.6;stroke-dasharray:5 4}
circle{fill:#cf8727;stroke:var(--vp-c-bg);stroke-width:2}
</style>
