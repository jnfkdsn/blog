<script setup>
import { computed, ref } from 'vue'
import '../recovery/trace.css'

// Probability masses from research/drift.py, before rounding the displayed totals.
const cases = [
  { p: '1.00', kept: 10000, hit: .065330391, w: [0,0,0,0], cut: [0,0,0,0] },
  { p: '0.99', kept: 8071, hit: .066976525,
    w: [.006370640,.001552680,.005342418,.000672683],
    cut: [.006370640,.001552680,.005342418,.000669786] },
  { p: '0.95', kept: 4539, hit: .071167933,
    w: [.048940451,.005850112,.031688088,.026913332],
    cut: [.048940451,.004556574,.031654716,.025401988] },
  { p: '0.90', kept: 2050, hit: 0,
    w: [.086845414,.078709944,.045973138,.083148309],
    cut: [.086845414,.073818129,.037680215,.072873087] }
]
const index = ref(2)
const row = computed(() => cases[index.value])
const sum = a => a.reduce((x,y) => x+y,0).toFixed(5)
const n = ref(8)
const percent = x => (100*x).toFixed(2)+'%'
</script>

<template>
  <figure class="restore-fig drift">
    <strong>截断发生在哪一步？</strong>
    <div class="opts" role="group" aria-label="选择 Top-p">
      Top-p
      <button v-for="(c,i) in cases" :key="c.p" :aria-pressed="index===i"
              @click="index=i">{{ c.p }}</button>
    </div>
    <div class="mass">
      <span>位次</span><span>全部前缀</span><span>首次删除</span>
      <template v-for="(w,i) in row.w" :key="i">
        <span>{{ i+1 }}</span>
        <span v-for="(x,j) in [w,row.cut[i]]" :key="j">
          {{ x.toFixed(5) }}
          <i aria-hidden="true"><b :class="j?'teal':'blue'" :style="{width:x*1000+'%'}" /></i>
        </span>
      </template>
      <b>合计</b><b class="blue">{{ sum(row.w) }}</b><b class="teal">{{ sum(row.cut) }}</b>
    </div>
    <figcaption>两列按原概率加权。每条横线全长为 0.10，合计先相加再舍入。左列给出上界，右列给出完整序列的 TV。</figcaption>
    <div class="note" aria-live="polite">还能生成 {{ row.kept }} 种答案。<br>
      <label>独立采样 {{ n }} 次，2596 至少出现一次的概率为
        <strong>{{ percent(1-(1-row.hit)**n) }}</strong>。
        <input v-model.number="n" type="range" min="1" max="64" aria-label="独立采样次数">
      </label>
      <span v-if="!row.hit">首位是 2 时，第二位只允许选 6，增加次数也无法生成 2596。</span>
    </div>
  </figure>
</template>

<style scoped>
.mass{display:grid;grid-template-columns:auto repeat(2,minmax(0,1fr));gap:.55rem .4rem;text-align:center}
.mass > b,.mass > span{padding:.15em;border-radius:.28rem}
.mass i,.mass i b{display:block;border-radius:.35rem;height:.43rem}
.mass i{background:var(--vp-c-divider);margin-top:.2rem}
.mass i b{background:currentColor}
@media(max-width:410px){.mass{font-size:.8rem}}
</style>
