<script setup>
import { computed, ref } from 'vue'
import '../unit.css'
const value = ref(32)
const t = computed(() => Math.floor(value.value/10))
const s = computed(() => value.value%10)
const j = computed(() => (t.value-1)/2)
const grid = (r,c,fn) => Array.from({length:r*c},(_,i)=>{
  const row=Math.floor(i/c), col=i%c
  return {row,col,v:fn(row,col)}
})
const boards=[
  ['X','时刻 × 仪器',3,grid(4,3,(r,c)=>10*r+c)],
  ['Y','仪器 × 时刻',4,grid(3,4,(r,c)=>10*c+r)],
  ['Z','仪器 × 选中时刻',2,grid(3,2,(r,c)=>10*(1+2*c)+r)]
]
</script>

<template>
  <figure class="ta-figure" aria-label="转置与切片的坐标追踪">
    <div class="ta-label">在任意表内选一格，着色格来自同一次测量。</div>
    <div class="boards">
      <section v-for="[name,role,n,items] in boards" :key="name">
        <div><b>{{ name }}</b> · {{ role }}</div>
        <div class="ta-grid" :style="{'--n':n}">
          <button v-for="{row,col,v} in items" :key="v" :aria-pressed="value===v"
            :aria-label="name+' 第 '+row+' 行第 '+col+' 列，值 '+v"
            @click="value=v">{{ v }}</button>
        </div>
        <div class="coord" v-if="name==='X'">X[{{ t }}, {{ s }}]</div>
        <div class="coord" v-else-if="name==='Y'">Y[{{ s }}, {{ t }}]</div>
        <div class="coord" v-else>{{ t%2 ? 'Z['+s+', '+j+']' : '未选入' }}</div>
      </section>
    </div>
    <figcaption class="ta-note" aria-live="polite">
      <template v-if="t%2">从 Z 的列 {{ j }} 往回查，1 + 2 × {{ j }} = {{ t }}。再交换下标，得到 X[{{ t }}, {{ s }}] = {{ value }}。</template>
      <template v-else>时刻 {{ t }} 变成 Y 的第 {{ t }} 列。切片只留下第 1、3 列，因此这个读数没有进入 Z。</template>
    </figcaption>
  </figure>
</template>
<style scoped>
.boards{display:grid;grid-template-columns:3fr 4fr 2.6fr;gap:16px;align-items:start;margin-top:10px}
.boards section{min-width:0;text-align:center;font-size:13px}
.boards .ta-grid{font-size:14px;margin:6px auto;max-width:calc(var(--n) * 54px)}
.coord{font-family:var(--vp-font-family-mono);color:var(--ta-ink)}
@media(max-width:680px){.boards{display:flex;flex-direction:column;align-items:stretch;gap:12px}.boards .ta-grid{max-width:calc(var(--n) * 64px)}}
</style>
