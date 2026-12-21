<script setup>
import { computed, ref } from 'vue'
import './research.css'
const d = ref(6)
const pos = Array.from({length:8},(_,i)=>8+i)
const reaches = p=>p>=15-d.value && p<=18-d.value
const overlap = computed(()=>pos.filter(p=>reaches(p)&&p>=12))
</script>

<template>
  <figure class="lm-study bridge">
    <div class="row"><b>A 与问号的距离</b>
      <div class="switch"><button v-for="i in [5,6,7]" :key="i" :aria-pressed="d===i" @click="d=i">{{i}} 步</button></div>
    </div>
    <div class="band indices"><span v-for="p in pos" :key="p">{{p}}</span></div>
    <div class="band"><span v-for="p in pos" :key="p" :class="{from:p===15-d, to:p===15}">{{p===15-d?'A':p===14?'B':p===15?'?':'·'}}</span></div>
    <div class="label">第一层中，A 能影响的行</div>
    <div class="band"><span v-for="p in pos" :key="p" :class="{from:reaches(p)}">{{reaches(p)?p:'·'}}</span></div>
    <div class="label">第二层的问号能读取的第一层行</div>
    <div class="band"><span v-for="p in pos" :key="p" :class="{to:p>=12}">{{p>=12?p:'·'}}</span></div>
    <div class="readout" aria-live="polite">
      <b>两组行的交集{{overlap.length?'为 '+overlap.join('、'):'为空'}}。</b>
      {{d===5?'只替换第 12 行，可能漏掉从第 13 行传来的影响。':d===6?'替换第 12 行，问号读到的四行就全部与另一条输入相同。':'第 12 行也读不到 A。换上它，答案分数应保持不变。'}}
    </div>
    <figcaption>位置从 0 开始，只画出末尾八个。下方两条色带都标在第一层的坐标上。</figcaption>
  </figure>
</template>

<style scoped>
.band{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:3px;margin:5px 0 12px;text-align:center}
.band span{padding:5px 0;border-radius:5px;color:var(--faint);background:var(--soft)}
.band.indices{margin:8px 0 0}
.band.indices span{padding-bottom:0;background:transparent}
.band .from,.band .to{color:var(--vp-c-bg);font-weight:600}
.band .from{background:var(--active)}
.band .to{background:var(--select)}
</style>
