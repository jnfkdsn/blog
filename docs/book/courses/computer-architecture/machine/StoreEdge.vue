<script setup>
import { ref,computed } from 'vue'
import '../circuits/circuit.css'
import rows from '../../../../../examples/computer-architecture/processor/results/loop.json'
const failed=ref(false)
const trace=computed(()=>rows.filter(r=>r.seq===12&&r.cycle>=60&&(!failed.value||r.cycle<64)))
</script>
<template>
<figure class="ckt">
 <div class="bar"><button :aria-pressed="!failed" @click="failed=false">允许写入</button><button :aria-pressed="failed" @click="failed=true">失败回应</button></div>
 <div class="grid" :style="{gridTemplateColumns:'5em repeat('+trace.length+',1fr)'}">
  <span>沿</span><b v-for="r in trace" :key="r.cycle">{{r.cycle}}</b>
  <template v-for="(name,j) in ['请求','接受','回应','失败','写使能']" :key="name">
   <span>{{name}}</span>
   <div v-for="r in trace" :key="r.cycle" class="bit" :class="{hot:[r.pins?.req,r.pins?.grant,r.pins?.reply,r.pins?.reply&&failed,r.phase==='W'][j]}"><b>1</b><span>0</span></div>
  </template>
  <span>沿后字节</span><span v-for="r in trace" :key="r.cycle" class="mono" :class="{hot:r.phase==='W'}">{{r.phase==='W'?'08':'ff'}}</span>
 </div>
 <div class="small" style="margin-top:10px">只显示地址 2300 的最低字节。成功时另外三个字节都从 ff 变为 00。</div>
 <div class="answer" aria-live="polite">{{failed?'第 63 拍以访问失败结束。最后一次成功提交是循环尾的分支。':'第 63 拍沿后已经得到许可，内存依然保持原值。再过一个沿才写入。'}}</div>
</figure>
</template>
<style scoped>.bit{background:var(--vp-c-bg);border-radius:3px}.bit b,.bit.hot span{display:none}.bit.hot{background:var(--tint)}.bit.hot b{display:inline}</style>
