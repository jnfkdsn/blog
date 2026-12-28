<script setup>
import { ref } from 'vue'
const count = ref(5), done = ref(1)
function select(n) { count.value=n; done.value=Math.min(done.value,n) }
</script>

<template>
  <section class="bench" aria-label="每次进入循环时谁负责上一块">
    <strong>每次进入循环时谁负责上一块</strong>
    <div class="bar">总轮数 <button v-for="n in [0,1,2,5,13]" :key="n" :aria-pressed="count===n" @click="select(n)">{{n}}</button></div>
    <div class="bar"><label>完成 {{done}} 轮 <input type="range" :min="0" :max="count" v-model.number="done" :disabled="!count"></label></div>
    <div class="flow">
      <div>当前循环头<br><b>{{done?'P'+done:'X'}}，首格 {{6+done}}</b><small>own = {{done?'真':'假'}}</small></div>
      <div v-if="done<count">下一轮<br><b>申请 P{{done+1}}</b><small>此刻内部存活 {{done?2:1}} 块</small></div>
      <div v-else>退出循环<br><b>返回 {{6+done}}</b><small>退出前先读最后的首格</small></div>
    </div>
    <div class="result" aria-live="polite">{{done?'用完后释放 P'+done:'借来的 X 不释放'}}。{{done<count?'随后传出 P'+(done+1)+' 与真。':'函数返回时存活 0 块。'}}<br>
      全程累计申请 {{count}} 次，峰值 <b>{{Math.min(count,2)}}</b> 块。
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
