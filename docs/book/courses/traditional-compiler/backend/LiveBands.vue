<script setup>
import { computed, ref } from 'vue'
import data from '../../../../../examples/traditional/first/results/backend-points.txt?raw'
const names = [['X','v0.1'],['Y','v1.1'],['N','v2.1'],['T','t1.1']]
const raw = data.split('\nswap\n')[1].split('\npressure\n')[0]
const points = raw.split('\n').map(line=>line.trim().split(/\s+/)).filter(r=>/^\d+$/.test(r[0]))
const cols = [6,7,8,9,10,11]
const ranges = names.map(([,v])=>points.filter(r=>r.slice(2).includes(v)).map(r=>Number(r[0])))
const hull = ref(false)
const cells = computed(()=>ranges.map(range=>cols.map(i=>range.includes(i)?1:
  hull.value && range[0]<i && i<range[range.length-1] ? 2 : 0)))
</script>
<template>
  <figure class="bands" aria-label="交换循环的占用点">
    <div class="modes">
      <button :aria-pressed="!hull" @click="hull=false">逐点占用</button>
      <button :aria-pressed="hull" @click="hull=true">连续区间</button>
    </div>
    <div aria-live="polite">
      <div class="band"><b>点</b><b v-for="j in cols" :key="j">{{j}}</b></div>
      <div v-for="([name],j) in names" :key="name" class="band">
        <b>{{name}}</b><span v-for="(v,k) in cells[j]" :key="k" :class="{live:v===1,extra:v===2}">{{ v===1?'●':v===2?'+':'·' }}</span>
      </div>
      <div class="band"><b>合计</b><b v-for="(_,k) in cols" :key="k">{{cells.filter(r=>r[k]).length}}</b></div>
      <figcaption>● 需要位置　· 空闲　<span v-if="hull">+ 区间额外覆盖</span>
        <div>{{hull?'N 的区间把两处空闲连起来，点 8 和 9 都算成四个值。':'点 8 和 9 只有 T、X 和 Y。旧 N 已经读完，新 N 还没写入。'}}</div>
      </figcaption>
    </div>
  </figure>
</template>
<style scoped>
.bands{font-size:14px;line-height:1.7;border:1px solid var(--vp-c-divider);border-radius:12px;padding:12px;margin:20px 0}
.modes{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
button{border:1px solid var(--vp-c-divider);border-radius:6px;padding:4px 9px}
.band{display:grid;grid-template-columns:2.2rem repeat(6,1fr);gap:3px;text-align:center;font:13px/2.3 var(--vp-font-family-mono);margin:3px 0}
.band span{background:var(--vp-c-bg-soft);border-radius:4px}
.band .live,button[aria-pressed=true]{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1);font-weight:700}
.band .extra{background:var(--vp-c-warning-soft);color:var(--vp-c-warning-1);font-weight:700}
figcaption{border-top:1px solid var(--vp-c-divider);padding-top:10px;margin-top:10px}
</style>
