<script setup>
import {ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const i=ref(1), j=ref(3), k=ref(1)
</script>
<template>
  <Diagram title="同一块 W，行主序的 3 × 5 与列主序的 5 × 3">
    <div class="rail">
      <label v-for="(limit,n) in [1,4,2]" :key="n">{{['i','j','p'][n]}}
        <select :value="[i,j,k][n]" @change="n===0 ? i=+$event.target.value : n===1 ? j=+$event.target.value : k=+$event.target.value">
          <option v-for="s in limit+1" :key="s" :value="s-1">{{s-1}}</option>
        </select>
      </label>
    </div>
    <div class="sub">物理元素偏移，行优先看 W，列优先看 Wᵀ</div>
    <div class="views">
      <div v-for="cols in [5,3]" :key="cols" :style="{gridTemplateColumns:'repeat('+cols+',1fr)'}">
        <template v-for="(_,q) in 15" :key="q">
          <b v-if="cols===5" :class="{mark:q===5*k+j}">{{q}}</b>
          <b v-else :class="{mark:q===3*j+k}">{{5*(q%3)+Math.floor(q/3)}}</b>
        </template>
      </div>
    </div>
    <div class="note" aria-live="polite">
      C[{{i}},{{j}}] 第 {{k+1}} 个乘积读 X[{{i}},{{k}}] 和 W[{{k}},{{j}}]。<br/>
      库算 Cᵀ[{{j}},{{i}}]，读 Wᵀ[{{j}},{{k}}] 和 Xᵀ[{{k}},{{i}}]。<br/>
      W 的偏移 {{k}} × 5 + {{j}} = {{j}} + 5 × {{k}} = <b>{{5*k+j}}</b>，X 的偏移 {{3*i+k}}。
    </div>
  </Diagram>
</template>
<style scoped>
.views{display:grid;grid-template-columns:5fr 3fr;align-items:center;gap:10px;margin:10px 0}
.views div{display:grid;gap:2px}
.views b{text-align:center;border:1px solid var(--art-line);border-radius:4px;font-size:.85rem;padding:3px 0}
.views .mark{border-color:var(--art-accent)}
select{font:inherit;cursor:pointer;border:1px solid var(--art-line);border-radius:5px;background:var(--vp-c-bg);padding:3px 12px}
</style>
