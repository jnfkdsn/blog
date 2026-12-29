<script setup>
import { computed, ref } from 'vue'
import Panel from '../boundaries/Panel.vue'
const square = ref(false)
const transposed = ref(true)
const a=computed(()=>square.value?[[1,2],[3,4]]:[[2,1,1],[0,5,-2]])
const x=computed(()=>square.value?[1,2]:[1,-2,3])
const b=computed(()=>transposed.value?a.value[0].map((_,j)=>a.value.map(r=>r[j])):a.value)
const c=computed(()=>a.value.map(row=>row.reduce((s,v,k)=>s+x.value[k]*v,0)))
const y=computed(()=>b.value.length===x.value.length ? b.value[0].map((_,j)=>x.value.reduce((s,v,k)=>s+v*b.value[k][j],0)):null)
</script>
<template>
<Panel title="同一组系数，从 Linear 交给矩阵乘">
  <div class="switches"><button :aria-pressed="!square" @click="square=false">2 × 3 权重</button><button :aria-pressed="square" @click="square=true">非对称方阵</button></div>
  <div class="switches"><button :aria-pressed="transposed" @click="transposed=true">转置后绑定</button><button :aria-pressed="!transposed" @click="transposed=false">直接传原数组</button></div>
  <div aria-live="polite">
    <div class="sub">输入 [{{x.join(', ')}}]。高亮第 0 号特征的系数。</div>
    <div class="matrices">
      <div v-for="(mat,k) in [a,b]" :key="k">
        <b>{{k?'B 的列':'A 的行'}}</b>
        <div class="data" v-for="(r,i) in mat" :key="i">
          <span v-for="(v,j) in r" :key="j" :class="{now:k?j===0:i===0}">{{v}}</span>
        </div>
      </div>
    </div>
    <div class="row"><span>所需乘积</span><strong>[{{c.join(', ')}}]</strong></div>
    <div class="note">{{y?'X @ B = ['+y.join(', ')+']。'+(transposed?'两边一致。':'形状合法，系数却读错了。'):'乘法内维不一致，3 与 2 无法配对。'}}</div>
  </div>
</Panel>
</template>
<style scoped>
.matrices{display:grid;grid-template-columns:repeat(2,1fr);gap:16px;margin:12px 0;text-align:center}.data{display:flex;gap:4px;justify-content:center;margin-top:4px}.data span{padding:4px 1px;min-width:25%;border-radius:5px;border:1px solid var(--art-line)}
</style>
