<script setup>
import { computed, ref } from 'vue'
import '../unit.css'

const area = ref(false)
const v = ref([3, 2])
// u = (2, 1). The top arrow receives two vectors, the dashed one a table.
const direct = computed(() => area.value ? 2*v.value[1]-v.value[0] : 2*v.value[0]+v.value[1])
const cells = computed(() => [2*v.value[0], 2*v.value[1], ...v.value])
const weights = computed(() => area.value ? [0,1,-1,0] : [1,0,0,1])
const through = computed(() => cells.value.reduce((sum,x,i)=>sum+x*weights.value[i],0))
</script>
<template>
 <figure class="ta-figure">
  <figcaption>双线性映射的两条计算路径</figcaption>
  <div class="ta-bar">
   <button :aria-pressed="!area" @click="area=false">点积</button>
   <button :aria-pressed="area" @click="area=true">有向面积</button>
   <button @click="v=[v[1],v[0]]">交换 v 的分量</button>
  </div>
  <svg viewBox="0 0 306 170" role="img" aria-label="从 U 与 V 的笛卡尔积到 W，可直接用双线性映射 b，或先经 τ 到达张量积，再用唯一的线性映射 T b 到达 W">
    <g fill="none" stroke="currentColor" stroke-width="1.7">
     <path d="M106 36H226m-8 -5 8 5 -8 5M54 59V115m-5 -8 5 8 5 -8"/>
     <path d="M111 137 239 61" stroke-dasharray="5 4" class="via"/>
     <path d="M229 61 239 61 234 70" class="via"/>
    </g>
    <g text-anchor="middle" fill="currentColor">
     <text x="54" y="41">U × V</text><text x="263" y="41">W = ℝ</text>
     <text x="54" y="144">U ⊗ V</text>
     <text x="165" y="24">b · 双线性</text>
     <text x="28" y="91">τ</text>
     <text x="218" y="127" class="via">T<tspan dy="4" font-size="12">b</tspan><tspan dy="-4"> · 线性</tspan></text>
    </g>
  </svg>
  <div aria-live="polite">
   <b>u = (2, 1)　v = ({{v.join(', ')}})</b>
   <div>直接算　2 × {{area?v[1]:v[0]}} {{area?'−':'+'}} 1 × {{area?v[0]:v[1]}} = {{direct}}</div>
   <div class="tables">
    <div v-for="(arr,key) in [cells,weights]" :key="key">
     <small>{{key?'线性映射的系数':'纯张量坐标'}}</small>
     <div class="ta-grid" style="--n:2">
      <span v-for="(x,i) in arr" :key="i" class="ta-cell"
            :class="{'ta-hit':weights[i]===1,'ta-alt':weights[i]===-1}">{{x}}</span>
     </div>
    </div>
   </div>
   <div class="ta-note">逐格相乘再相加　{{area?cells[1]+' − '+cells[2]:cells[0]+' + '+cells[3]}} = {{through}}</div>
  </div>
 </figure>
</template>
<style scoped>
svg{display:block;width:100%;max-width:380px;margin:auto;font-size:16px}
.via{color:var(--ta-accent)}
.tables{display:grid;grid-template-columns:1fr 1fr;gap:16px;text-align:center;margin-top:12px}
.ta-grid{margin-top:5px}
</style>
