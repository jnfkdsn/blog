<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const b = ref(4)
const jump = ref(true)
const rows = computed(()=>{
  const a=[0,40,41,jump.value?90:42], y=[0,40,60,61]
  return [1,2,3].map(k=>({k,n:Math.min(3,b.value-k)})).filter(x=>x.n>=1).map(({k,n})=>({k,n,a:a[n],y:y[k],score:a[n]+y[k]}))
})
const top = computed(()=> Math.max(...rows.value.map(x=>x.score)))
</script>

<template>
  <figure class="restore-fig">
    <strong>固定 A、B 的收益曲线，枚举给 B 的次数</strong>
    <div class="opts"><button @click="jump=!jump" :aria-pressed="jump">A 第三次达到 {{jump?90:42}}%</button></div>
    <label>总额度 {{b}} 次<input type="range" min="2" max="6" step="1" v-model.number="b"></label>
    <div v-for="r in rows" :key="r.k" class="result">
      <div>A 用 {{r.n}} 次，B 用 {{r.k}} 次 <b v-if="r.score===top">· 最优</b></div>
      <div class="sums"><span class="teal" :style="{width:r.a/1.6+'%'}">{{r.a}}%</span><span class="blue" :style="{width:r.y/1.6+'%'}">{{r.y}}%</span></div>
      <small>期望答对 {{(r.score/100).toFixed(2)}} 题</small>
    </div>
    <figcaption>绿色和蓝色分别表示 A 和 B 的正确率。每题至少一次、至多三次。切换按钮可取消 A 在第三次的收益跳变。</figcaption>
  </figure>
</template>

<style scoped>
.result{margin:.65rem 0}.sums{display:flex;gap:.12rem;margin-top:.25rem}.sums span{border-radius:.3rem;text-align:center;line-height:2}
</style>
