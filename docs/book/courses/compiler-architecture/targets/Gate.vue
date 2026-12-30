<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const sides=ref([false,false,true,true])
const arcs=[[0,1,6],[1,2,100],[1,3,100]]
const paid=computed(()=>arcs.map(([a,b,c])=>!sides.value[a]&&sides.value[b]?c:0))
const best=computed(()=>!sides.value[0]&&(sides.value[2]||sides.value[3])?6:0)
const names=['H','z','P','Q']
</script>
<template>
  <Diagram title="一项上传费用怎样变成三条有向弧">
    <div class="sub">点击结点换侧。这里只计算 H 的上传，100 代表足够大的容量。</div>
    <div class="switches">
      <button v-for="(n,i) in names" :key="n" :aria-pressed="sides[i]" @click="sides[i]=!sides[i]">{{n}} · {{sides[i]?'设备':'主机'}}</button>
    </div>
    <div v-for="([a,b,c],i) in arcs" :key="b" class="row">
      <strong>{{names[a]}} → {{names[b]}}</strong>
      <span :class="paid[i]?(c===100?'alert':'mark'):''">容量 {{c}}　{{paid[i]?'割穿，计 '+c:'不收费'}}</span>
    </div>
    <div class="note" aria-live="polite">
      当前 {{paid.reduce((a,b)=>a+b,0)}}。固定 H、P、Q，只移动 z，最低 {{best}}。
      {{paid.includes(100)?'把 z 移到设备侧，避开大容量弧。':paid[0]&&!best?'没有设备读者，可以把 z 放回主机侧。':'当前 z 已经最优。'}}
    </div>
  </Diagram>
</template>
