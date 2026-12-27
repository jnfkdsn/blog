<script setup>
import { computed, ref } from 'vue'
const step=ref(0)
const root=computed(()=>step.value===0?'root':'x')
const last=computed(()=>step.value===2?'x':'again')
</script>

<template>
<section class="bench" aria-label="改写共享加法的定义使用关系">
  <div class="bar"><button v-for="(t,i) in ['原图','替换 root','再替换 again']" :key="t" :aria-pressed="step===i" @click="step=i">{{t}}</button></div>
  <div class="flow mono">
    <div><small>共享定义</small>z = 0<br><span v-if="!step">root = x + z</span><b v-else>root 已删除</b></div>
    <div><small>两条后继计算</small>consumer = <b>{{root}}</b> + 1<br><template v-if="step!==2">again = <b>{{root}}</b> + z</template><b v-else>again 已删除</b></div>
  </div>
  <div class="mono">left = z + x　 unknown = x + n</div>
  <div class="result mono" aria-live="polite">return <b>{{root}}</b>, consumer, <b>{{last}}</b>, left, unknown</div>
  <small>z 的使用次数为 {{3-step}}。{{step===2?'left 仍然使用它。':'每次只消除一条右加零。'}}</small>
</section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
