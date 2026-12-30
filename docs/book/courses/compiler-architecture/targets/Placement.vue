<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const c=ref(false), w=ref(false)
const size={X:24,W:60,b:20,C:40,Y:40}
const rows=computed(()=>['全 CPU','CPU 乘法','全 GPU'].map((name,i)=>{
  const up=['','Cb',w.value?'Xb':'XWb'][i]
  const down=i===0?'':c.value&&i===2?'YC':'Y'
  const bytes=[...(up+down)].reduce((a,x)=>a+size[x],0)
  const cost=2*(up+down).length+bytes/10
  const compute=[28,17,3][i]
  return {name,up,down,bytes,cost,compute,total:compute+cost}
}))
const winner=computed(()=>rows.value.reduce((a,b)=>a.total<b.total?a:b))
</script>
<template>
  <Diagram title="改变返回集合与权重位置，重新合计一次请求">
    <div class="switches">
      <button :aria-pressed="c" @click="c=!c">{{c?'返回 C 和 Y':'只返回 Y'}}</button>
      <button :aria-pressed="w" @click="w=!w">{{w?'两处已有 W':'只有主机有 W'}}</button>
    </div>
    <div v-for="r in rows" :key="r.name" class="row">
      <b>{{r.name}}<span class="sub">{{r.bytes}} B</span></b>
      <div>
        <div>{{r.up?'↑ '+[...r.up].join(' · ')+'　↓ '+[...r.down].join(' · '):'无跨设备移动'}}</div>
        <div class="track"><i class="first" :style="{width:r.compute/35*100+'%'}"></i><i :style="{width:r.cost/35*100+'%'}"></i></div>
        <span class="sub">计算 {{r.compute}} ＋ 传输 {{r.cost}} ＝ {{r.total}}</span>
      </div>
    </div>
    <div class="note" aria-live="polite">按串行模型选 {{winner.name}}，总计 {{winner.total}}。{{c?'混合方案的 C 就在主机。':'全 GPU 方案让 C 留在设备。'}}</div>
  </Diagram>
</template>
<style scoped>
.track{display:flex}
.track i{border-radius:0}
</style>
