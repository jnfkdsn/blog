<script setup>
import { computed, ref } from 'vue'
import '../../../book/courses/inference-systems/recovery/trace.css'
const mode = ref(0)
const short = ref(false)
const cut = ref(false)
const early = computed(() => short.value || cut.value)
const start = computed(() => (mode.value === 2 || (early.value && mode.value === 0)) ? 1 : 2)
const a = computed(() => early.value ? ['交付空答', mode.value===1?'保留页':'', ''] : ['生成 4', '交付 4', ''])
</script>
<template>
  <figure class="restore-fig release-time">
    <strong>同一个随机数下，两条请求何时交付</strong>
    <div class="opts" role="group" aria-label="A 的随机数">
      <button v-for="(u,i) in ['0.30','0.80']" :key="u" :aria-pressed="short===(i===0)" @click="short=i===0">取 {{ u }}</button>
      <label><input v-model="cut" type="checkbox"> A 用 Top-p 0.55</label>
    </div>
    <div class="opts" role="group" aria-label="改变可用页">
      <button v-for="(s,i) in ['一页','一页，延后释放','两页']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{ s }}</button>
    </div>
    <div class="slots">
      <b>时刻</b><b v-for="i in 3" :key="i">{{i-1}} → {{i}}</b>
      <b>A</b><span v-for="(v,i) in a" :key="i" :class="v==='保留页'?'gold':v?'blue':''">{{ v||'—' }}</span>
      <b>B</b><span>未到</span><span v-for="i in [1,2]" :key="i" :class="i===start?'teal':i<start?'gold':''">{{ i===start?'交付 4':i<start?'等页':'—' }}</span>
    </div>
    <div class="note" aria-live="polite">截至时刻 2，A {{ early?'空答':'答对' }}，B {{ start===1?'按时答对':'迟到' }}。B 从到达到交付经历 {{ start }} 轮。</div>
    <figcaption>A 随机数小于 0.60 时原本就会结束。取 0.80 再切换截断，观察 A 少执行的一轮能否让 B 提前。</figcaption>
  </figure>
</template>
<style scoped>
.slots{display:grid;grid-template-columns:auto repeat(3,1fr);gap:.3rem;text-align:center;align-items:center}
.slots span{padding:.38rem .05rem;border-radius:.32rem}
.slots > :nth-child(4n+3){border-right:2px dashed var(--sand);border-radius:.32rem 0 0 .32rem}
input{accent-color:var(--sea)}
@media(max-width:470px){.slots{font-size:.76rem;gap:.15rem}}
</style>
