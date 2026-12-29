<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const cap=ref(20)
const rows=computed(()=>[
 {type:'全注意力',pages:[1,2,3,4,5],len:cap.value},
 {type:'滑窗',pages:[1,2,4,5],len:cap.value===20?20:Math.min(cap.value,8)},
 {type:'递推',pages:[2,4],len:Math.floor(cap.value/8)*8}
])
function used(row,i,k){
 const b=row.len/4
 return i<=b && (k===0|| i>b-(k===1?2:1))
}
</script>

<template>
<figure class="ve hy" data-demo="Scan">
<div class="controls"><button v-for="v in [20,16,12,8,4]" :key="v" :aria-pressed="cap===v" @click="cap=v">上限 {{v}}</button></div>
<div aria-live="polite">
<div v-for="(row,k) in rows" :key="row.type">
<div class="hy-row"><strong>{{row.type}}</strong><span class="hy-value">支持到 {{row.len}}</span></div>
<div class="hy-grid" style="--count:5"><b v-for="i in 5" :key="i" :class="{'hy-ok':row.pages.includes(i),'hy-active':used(row,i,k),'hy-lost':i*4<=cap&&!row.pages.includes(i)}">{{row.pages.includes(i)?i*4:'缺'}}</b></div>
</div>
<div class="hy-note">{{cap===20?'滑窗只需第 4、5 页。递推只能回到 16。':cap===16?'第 3 页缺失，滑窗找不到以 16 结束的连续两页。':cap===12?'滑窗退到 8。第 3 页末也没有递推状态。':cap===4?'滑窗可用第一短段，递推只能从头算。':'在 8 处，三个条件都满足。'}}</div>
</div>
<figcaption>每格标出该页结束时的长度。绿色表示有记录，蓝框标出各自查找结果要用的页。三行都从按钮给出的同一上限出发。</figcaption>
</figure>
</template>
