<script setup>
import {ref,computed} from 'vue'
import '../unit.css'
const a=[[1,2,3],[0,1,1]], b=[[1,0],[1,1],[0,1]], w=[2,3,5]
const point=ref(1), channel=ref(1), all=ref(false)
const rows=computed(()=>[0,1,2,3].map(n=>{
 const i=n>>1, k=n%2
 let y=10
 const steps=w.map((v,j)=>{
    const old=y
    y+=a[i][j]*b[j][k]*v
    return {j,old,y,mul:[a[i][j],b[j][k],v].join(' × ')}
 })
 return {i,k,n,y,steps}
}))
</script>
<template>
 <figure class="ta-figure">
  <figcaption>同一批乘积，按结果位置或按通道查看</figcaption>
  <div class="ta-bar"><button :aria-pressed="!all" @click="all=false">固定 (i, k)</button><button :aria-pressed="all" @click="all=true">固定 j</button></div>
  <div v-if="!all" class="ta-grid" style="--n:2"><button v-for="r in rows" :key="r.n" :aria-pressed="point===r.n" @click="point=r.n">Y[{{ r.i }},{{ r.k }}] = {{ r.y }}</button></div>
  <div v-else class="ta-bar"><button v-for="(_,j) in w" :key="j" :aria-pressed="j===channel" @click="channel=j">j = {{ j }}</button></div>
  <div class="ta-note" aria-live="polite">
   <small>(i, k, j)　旧值 + A[i,j] × B[j,k] × w[j] = 新值</small>
   <template v-for="r in rows.filter(r=>all || r.n===point)" :key="r.n">
    <div class="ta-row" v-for="s in r.steps.filter(s=>!all || s.j===channel)" :key="s.j">
      <b class="ta-cell ta-hit">({{ r.i }},{{ r.k }},{{ s.j }})</b><span>{{ s.old }} + {{ s.mul }} = {{ s.y }}</span>
    </div>
   </template>
   {{ all ? '每行属于不同的输出。旧值已计入更早的通道。' : '沿 j 递增。上一行的新值成为下一行的旧值。' }}
  </div>
 </figure>
</template>
