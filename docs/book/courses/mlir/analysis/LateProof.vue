<script setup>
import { ref, computed } from 'vue'
const again=ref(true)
const stage=ref(0)
const preview=computed(()=>stage.value===0?'B':'⊤')
const value=computed(()=>again.value?120:20)
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button :aria-pressed="stage===0" @click="stage=0">只见入口</button>
      <button :aria-pressed="stage===1" @click="stage=1">回边已传播</button>
    </div>
    <div class="flow">
      <div>入口 20 → B</div>
      <div>回边 120 → {{stage?'⊤':'尚未到达'}}</div>
      <div>头部 <b>{{preview}}</b> · {{stage?'保留比较':'不能提前使用'}}</div>
    </div>
    <label><input type="checkbox" v-model="again">本次运行经过回边</label>
    <div class="result" aria-live="polite">具体运行中比较的左值　{{again?'20 → 120':'20'}}<br>
    实际返回 {{Number(value < 100)}}，若第一次访问就替换，会返回 1。<br>
    <b>{{again?'这次输入能暴露错误。':'这次输入没有暴露错误。'}}</b>
    <small>切换运行输入不改变编译时要覆盖的两条路径。</small></div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
