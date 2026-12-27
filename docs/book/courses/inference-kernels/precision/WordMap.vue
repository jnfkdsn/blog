<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const lane=ref(0),tile=ref(0),phase=ref(0)
const cells=computed(()=>Array.from({length:8},(_,i)=>({
 k:2*(lane.value%4)+(i%2)*8+(i>>2),
 n:(lane.value>>2)+16*tile.value+((i>>1)%2)*8
})))
const selected=computed(()=>[0,4,1,5].map(j=>j+phase.value*2))
</script>
<template>
<figure class="ker pr-wordmap">
 <div class="panel">
  <div class="top">Marlin 一个字中的矩阵坐标<span class="label">16 × 64 权重块</span></div>
  <label class="line">线程 {{ lane }}<input type="range" min="0" max="31" v-model.number="lane"></label>
  <div class="options"><button v-for="i in [0,1,2,3]" :key="i" @click="tile=i" :aria-pressed="tile===i">小块 {{ i }}</button></div>
  <div class="cells"><div v-for="(p,i) in cells" :key="i" :class="{hit:selected.includes(i)}"><small>码 {{ i }}</small><b>({{p.k}}, {{p.n}})</b></div></div>
  <div class="options"><button v-for="(m,i) in ['原字解包','右移 8 位后解包']" :key="i" @click="phase=i" :aria-pressed="phase===i">{{ m }}</button></div>
  <div class="answer" aria-live="polite">依次得到码 {{ selected.join("、") }}。对应 (K, N) 为 {{ selected.map(j=>"("+cells[j].k+", "+cells[j].n+")").join("、") }}。</div>
 </div>
 <figcaption>小块从左到右编号。格子从最低四位开始排列。高亮标出下一篇解包函数一次取出的四个值。</figcaption>
</figure>
</template>
<style scoped>
.cells{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px}.cells>div{text-align:center;border-radius:6px;background:var(--vp-c-bg-soft);padding:5px 0}.cells b{display:block;font-size:13px}.cells .hit{background:var(--tile);color:var(--ac)}
</style>
