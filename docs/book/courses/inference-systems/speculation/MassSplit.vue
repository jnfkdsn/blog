<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const q = ref(25)
const wrong = ref(false)
const same = computed(() => [Math.min(q.value,75),Math.min(100-q.value,25)])
const reject = computed(() => 100-same.value[0]-same.value[1])
const a = computed(() => wrong.value ? same.value[0]+reject.value*.75 : 75)
const bars = computed(() => [
  ['草稿', q.value,0,100-q.value,0],
  ['目标', 75,0,25,0],
  ['交付', same.value[0],a.value-same.value[0],same.value[1],100-a.value-same.value[1]],
])
</script>

<template>
  <figure class="restore-fig">
    <label>草稿提议 A 的概率　{{ q }}%
      <input type="range" v-model.number="q" min="0" max="100" step="5">
    </label>
    <div class="opts">
      <button :aria-pressed="!wrong" @click="wrong=false">按残差补抽</button>
      <button :aria-pressed="wrong" @click="wrong=true">直接按目标重抽</button>
    </div>
    <div v-for="[name,x,add,y,rest] in bars" :key="name">
      <div class="row"><b>{{ name }}</b><span>A {{ x+add }}%　B {{ y+rest }}%</span></div>
      <div class="bar" aria-hidden="true">
        <i v-for="(n,j) in [x,add,y,rest]" :key="j" :class="{extra:j%2}" :style="{width:n+'%'}"/>
      </div>
    </div>
    <div class="note" aria-live="polite">接受 {{ 100-reject }}%，补抽 {{ reject }}%。{{ !reject ? '无需计算残差。' : a===75 ? '两项输出都符合目标。' : '交付 A 的概率偏'+(a>75?'高':'低')+'了 '+Math.abs(a-75)+' 个百分点。' }}</div>
    <figcaption>左侧青色为 A，右侧棕色为 B，斜纹表示补抽的份额。把滑块移到目标的 75%，再比较两种办法。</figcaption>
  </figure>
</template>

<style scoped>
.row,.bar{display:flex;justify-content:space-between}.bar{overflow:hidden;border-radius:5px;margin:.16rem 0 .6rem;height:22px}
i{background-color:#148379}i:nth-child(n+3){background-color:#bc702a}
i.extra{background-image:repeating-linear-gradient(120deg,transparent 0 5px,#ffffffb0 5px 8px)}
</style>
