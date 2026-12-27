<script setup>
import { ref, computed } from 'vue'
const pos=ref(0)
const stages=[
['源程序','if t > 99 { t = 99 }','先按源语义确认 t 的前一次赋值，再看这次写回。'],
['SCF','%4 = scf.if %3 → i32','真边交出常量，假边保留上一条 if 的结果 %2。'],
['自定义方言','%1 = my.clamp %0 bounds(0, 99)','两个比较和两次选择成为一个有界操作。'],
['整数运算','%2 = arith.minsi %1, %c99_i32','此处的 %1 已是 maxsi 的结果。'],
['LLVM IR','%5 = call i32 @llvm.smin.i32(i32 %4, i32 99)','未进入第二次限幅时，%5 沿假边送进 phi。']
]
</script>

<template>
  <section class="bench">
    <small>跟踪 t 的第一次完整限幅 · 各层的临时编号各自有效</small>
    <div class="bar"><button v-for="([label],i) in stages" :key="label" :aria-pressed="pos===i" @click="pos=i">{{label}}</button></div>
    <div aria-live="polite" class="result"><b class="mono">{{stages[pos][1]}}</b><br>{{stages[pos][2]}}</div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
