<script setup>
import { ref, computed } from 'vue'
import '../unit.css'
const letters=ref(true)
const example=ref(0)
const choices=['ABA','AAB','BBA']
const groups=computed(()=>choices[example.value])
const items=computed(()=>letters.value?['a','b','c']:[2,3,5])
const fold=xs=>letters.value?xs.join(''):xs.reduce((x,y)=>x+y,0)
const bins=computed(()=>[...'ABC'].map(k=>items.value.filter((_,i)=>groups.value[i]===k)))
const sums=computed(()=>bins.value.map(fold))
const order=computed(()=>bins.value.slice(0,2).flat())
const first=computed(()=>fold(sums.value.slice(0,2)))
const direct=computed(()=>fold(items.value))
const fmt=x=>x===''?'空串':x
</script>
<template>
  <figure class="ta-figure" aria-label="分组次序和直接次序">
    <div class="ta-bar">
      <button :aria-pressed="!letters" @click="letters=false">数值求和</button>
      <button :aria-pressed="letters" @click="letters=true">拼接日志</button>
    </div>
    <div class="ta-label">按原记录次序，选择各自的传感器</div>
    <div class="ta-bar"><button v-for="(key,i) in choices" :key="key" :aria-pressed="i===example" @click="example=i">{{ [...key].join(' · ') }}</button></div>
    <div class="ta-grid" style="--n:3">
      <div v-for="(v,i) in sums" :key="i" class="ta-cell">
        <small>{{ 'ABC'[i] }} · 房间 {{ i===2?0:1 }}</small>
        <span>{{ bins[i].join(' , ')||'无记录' }}</span>
        <b>→ {{ fmt(v) }}</b>
      </div>
    </div>
    <div class="ta-row"><span>房间 1，先 A 后 B</span><span class="ta-cell ta-alt">{{ order.join(' · ') }} → {{ first }}</span></div>
    <div class="ta-row"><span>房间 1，按记录号</span><span class="ta-cell ta-hit">{{ items.join(' · ') }} → {{ direct }}</span></div>
    <figcaption class="ta-note" aria-live="polite">{{ example===1?'记录本来就按 A、B 排好。':letters?'拼接改变了字母的先后。':'记录次序已变，整数和保持不变。' }} 房间 0 得到{{ fmt(sums[2]) }}。</figcaption>
  </figure>
</template>
<style scoped>
.ta-figure .ta-cell{gap:4px;min-width:0;padding:6px 3px}
.ta-grid{margin:12px 0 18px}
</style>
