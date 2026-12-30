<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const i=ref(1), shift=ref(false)
const ranges=[[0,576],[576,689],[640,689],[552,568]]
const row=computed(()=>{
 const [p,z]=ranges[i.value],l=Math.max(p,544),r=Math.min(608,z),s=shift.value?9:0
 return {p,z,n:Math.max(0,r-l),src:l-544,dst:l-p+s}
})
</script>

<template>
<figure class="ve vc gen ext" data-demo="MediaSlice">
<div class="controls">
<button v-for="(t,n) in ['首次分块','第二段','命中 640','只取中间 16 行']" :key="t" :aria-pressed="n===i" @click="i=n">{{t}}</button>
<button :aria-pressed="shift" @click="shift=!shift">前面加 9 行</button>
</div>
<b>请求区间 [{{row.p}}, {{row.z}})</b>
<div class="coords tiny" style="--columns:8">
<span v-for="k in 64" :key="k" :class="{live:k-1>=row.src && k-1<row.src+row.n}">{{k-1}}</span>
</div>
<div class="detail" aria-live="polite">
<template v-if="row.n"><b>读特征 [{{row.src}}, {{row.src+row.n}})</b><br>写批内 [{{row.dst}}, {{row.dst+row.n}})</template>
<template v-else>图片区间已结束，不取特征。</template>
</div>
<figcaption>格子按方图的合并后网格排列。加上另一条请求和只取中间 16 行是索引推演，其他三种起点见实测。</figcaption>
</figure>
</template>
