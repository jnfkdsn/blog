<script setup>
import { ref, computed } from 'vue'
import first from '../../../../../examples/inference-optimization/results/deploy/matrix/fixed.json'
import second from '../../../../../examples/inference-optimization/results/deploy/matrix2/fixed.json'
import './plots.css'

const label = ref('cross')
const interaction = ref(false)
const samples = computed(() => [first, second].flatMap(data => {
  const rows = data.rows[label.value]
  return [0, 4, 8].map(start => {
    const differences = rows.slice(start, start + 4).map(r => {
      const direct = r['11'].ms - r['10'].ms
      return interaction.value ? direct - (r['01'].ms - r['00'].ms) : direct
    })
    return differences.reduce((a,b) => a+b, 0) / differences.length
  })
}))
const plans = computed(() => first.rows[label.value][0])
const signed = x => (x > 0 ? '+' : '') + x.toFixed(3)
</script>

<template>
  <figure class="runfig deploy-plot">
    <div class="frame">
      <div class="heading">同一份测量，两种时间差</div>
      <div class="controls">
        <button v-for="key in ['cross','same','all','tail']" :key="key"
                :aria-pressed="key === label" @click="label = key">{{ first.cases[key][0] }} 项</button>
      </div>
      <div class="controls">
        <button :aria-pressed="!interaction" @click="interaction = false">读前缀，粗减细</button>
        <button :aria-pressed="interaction" @click="interaction = true">时间交互</button>
      </div>
      <div class="note">读取后，细表 {{ plans['10'].plan[1] }} 行，粗表 {{ plans['11'].plan[1] }} 行</div>
      <div v-for="(v,i) in samples" :key="i" class="smallrow">
        <span>进程 {{ i < 3 ? 1 : 2 }} · {{ 1+i%3 }}</span>
        <div class="track" style="position:relative">
          <i style="position:absolute;left:50%;width:1px;bottom:0;top:0;background:var(--quiet)" />
          <i :class="{gold:v<0}" :style="{marginLeft:50+Math.min(0,v)*12.5+'%',width:Math.abs(v)*12.5+'%'}" />
        </div>
        <span class="number">{{ signed(v) }}</span>
      </div>
      <div class="result" aria-live="polite">
        {{ interaction ? '交互为正，表示读前缀后粗减细的差值变大。' : '差值为正，表示该组内细表平均更快。' }}
        范围 {{ signed(Math.min(...samples)) }} 到 {{ signed(Math.max(...samples)) }} ms。
      </div>
    </div>
    <figcaption>一条横线对应连续四轮的平均差。中线为零，两端为正负 4 ms。选 32 项时两表命中后使用同一规格，切到交互项还要扣除不读前缀时的差值。</figcaption>
  </figure>
</template>
