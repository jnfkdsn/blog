<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const same = ref(false)
const chosen=ref(1)
const x=computed(()=>same.value?[[1,3],[3,1]]:[[1,3],[5,9]])
const m=computed(()=>x.value.map(([a,b])=>(a+b)/2))
const cell=computed(()=>[Math.floor(chosen.value/2),chosen.value%2])
const mismatches=computed(()=>m.value[0]!==m.value[1] && cell.value[0]!==cell.value[1])
</script>
<template>
<Panel title="一份行均值，两种读取">
  <div class="switches"><button :aria-pressed="!same" @click="same=false">均值不同</button><button :aria-pressed="same" @click="same=true">均值相同</button></div>
  <div aria-live="polite">
    <div class="sub">输入 X = [{{x.map(r=>'['+r.join(', ')+']').join(', ')}}]，均值为 [{{m.join(', ')}}]。点一下两个结果中的任意位置。</div>
    <div class="both">
      <div v-for="(label,k) in ['按 i 取','按 j 取']" :key="k">
        <b>{{label}}</b>
        <div class="matrix">
          <button v-for="(n,h) in x.flat()" :key="h" :aria-pressed="chosen===h" @click="chosen=h"
                  :aria-label="label+'，位置 '+Math.floor(h/2)+','+h%2">{{n-m[k?h%2:Math.floor(h/2)]}}</button>
        </div>
        <div>{{x.flat()[chosen]}} − m[{{cell[k]}}] = {{x.flat()[chosen]-m[cell[k]]}}</div>
      </div>
    </div>
    <div class="note">位置 ({{cell.join(', ')}})　{{mismatches?'两个结果不同。':same?'两个均值相同，整张表都看不出差别。':'对角线上的两个下标相等，试试另一个位置。'}}</div>
  </div>
</Panel>
</template>
<style scoped>
.both{display:grid;grid-template-columns:1fr 1fr;gap:8px;text-align:center;margin:14px 0}.matrix{display:grid;grid-template-columns:1fr 1fr;gap:4px;margin:6px 0}.both>div{font-size:.91em}
</style>
