<script setup>
import {ref,computed} from 'vue'
import Diagram from '../planning/Diagram.vue'
const s=ref(2), keep=ref(true)
const rows=computed(()=>[
  ['X 的设备副本','乘法',1],['C 的设备副本',keep.value?'下载 C':'后处理',keep.value?4:2],
  ['Y 的设备副本','下载 Y',3],['设备代码','后处理',2]
])
</script>
<template>
  <Diagram title="沿一条流检查每块存储的最后一次访问">
    <div class="switches">
      <button :aria-pressed="keep" @click="keep=!keep;s=Math.min(s,3)">{{keep?'返回 C、Y':'只返回 Y'}}</button>
    </div>
    <div class="sub">选择已确认完成的最后一项，假设没有其他使用者</div>
    <div class="switches">
      <button v-for="(n,i) in ['上传','乘法','后处理','下载 Y','下载 C'].slice(0,keep?5:4)" :key="n" :aria-pressed="s===i" @click="s=i">{{n}}</button>
    </div>
    <div v-for="[n,last,t] in rows" :key="n" class="row">
      <b>{{n}}</b><span>{{last}}用完后　<strong :class="s>=t?'mark':'alert'">{{s>=t?'本请求不再需要':'仍须保留'}}</strong></span>
    </div>
    <div class="note" aria-live="polite">可向调用者交出完整结果吗？{{s>=(keep?4:3)?'可以，宿主上的所需结果都已就绪。':s===3?'还要等 C。':'还要等下载完成。'}}</div>
  </Diagram>
</template>
