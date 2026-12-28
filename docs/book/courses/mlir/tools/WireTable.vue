<script setup>
import { ref, computed } from 'vue'
const i=ref(1)
const files=[['旧操作','6','1','0d'],['两次移动','6','2','0d'],['两次移动','5','2','0b']]
const file=computed(()=>files[i.value])
</script>

<template>
  <section class="bench device-plot" aria-label="同一份文件交给两版工具">
    <strong>同一份文件交给两版工具</strong>
    <div v-for="(f,k) in files" :key="k" class="chain">
      <button :aria-pressed="i===k" @click="i=k">{{k+1}} · {{f[0]}}</button>
      <span :class="{active:i===k}">格式 {{f[1]}}</span><span :class="{active:i===k}">方言 {{f[2]}}</span>
    </div>
    <small>第五个字节为 0x{{file[3]}}。两版工具的生产者字符串都为 MLIR20.1.8。</small>
    <div class="stack" aria-live="polite">
      <div class="band" :class="i===0?'on':'edge'"><strong>opt1</strong><span>{{i===0?'原义展开，得到 19':'拒绝方言版本 2'}}</span></div>
      <div class="band on"><strong>opt2</strong><span>{{i===0?'补入步幅 1，得到 19':'按原有步幅展开，得到 24'}}</span></div>
    </div>
    <div class="result">{{i===0?'比较同一旧输入在两端的结果。':'切换第 2、3 行，只有外层格式改变。'}}</div>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
