<script setup>
import { computed, ref } from 'vue'
const r=ref(2), c=ref(3), k=ref(4)
const h=computed(()=>Math.min(3-r.value,2)), w=computed(()=>Math.min(5-c.value,3))
const grids=computed(()=>[
  ['A',3,k.value,(i,j)=>i>=r.value&&i<r.value+h.value],
  ['B',k.value,5,(i,j)=>j>=c.value&&j<c.value+w.value],
  ['D、C、Z',3,5,(i,j)=>i>=r.value&&i<r.value+h.value&&j>=c.value&&j<c.value+w.value],
  ['偏置',1,5,(i,j)=>j>=c.value&&j<c.value+w.value]
])
</script>

<template>
  <section class="bench" aria-label="一个输出块用到的行、列与全部 k">
    <strong>一个输出块用到的行、列与全部 k</strong>
    <div class="bar"><button v-for="[i,j] in [[0,0],[0,3],[2,0],[2,3]]" :key="i+','+j" @click="r=i;c=j" :aria-pressed="i===r&&j===c">({{i}},{{j}})</button>
      <label>K = {{k}} <input type="range" min="0" max="4" v-model.number="k"></label></div>
    <div class="matrices">
      <div v-for="[name,m,n,use] in grids" :key="name">{{name}}　{{m}}×{{n}}
        <div v-if="m*n" class="gridbox" :style="{'--cols':n}">
          <span v-for="p in m*n" :key="p" :class="{pick:use(Math.floor((p-1)/n),(p-1)%n)}">{{use(Math.floor((p-1)/n),(p-1)%n)?'●':'·'}}</span>
        </div><small v-else>空矩阵</small>
      </div>
    </div><div class="result" aria-live="polite">块形 {{h}}×{{w}}，取 {{h*w}} 项初值、{{w}} 项偏置，做 {{h*w*k}} 次标量乘法。{{k===0?'没有乘积贡献，C 仍须取 D。':''}}</div>
  </section>
</template>

<style scoped>
@import './board.css';
.matrices{display:grid; grid-template-columns:repeat(2, minmax(0,1fr));gap:.6rem}
.gridbox span{min-height:1.25rem;padding:0;font-size:.72rem}
</style>
