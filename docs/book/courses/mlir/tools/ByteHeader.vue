<script setup>
import { ref, computed } from 'vue'
const n=ref(6)
const prefix=computed(()=>n.value<128?1:2)
const digits=computed(()=>Number((n.value<<prefix.value)+(1<<(prefix.value-1))&255).toString(2).padStart(8,'0'))
const bytes=computed(()=>[parseInt(digits.value,2),...(prefix.value===2?[n.value>>6]:[])].map(b=>b.toString(16).padStart(2,'0')).join(' '))
</script>

<template>
  <section class="bench device-plot" aria-label="从最低位读长度前缀">
    <strong>从最低位读长度前缀</strong>
    <div class="bar"><button v-for="v in [5,6,127,128,129]" :key="v" :aria-pressed="n===v" @click="n=v">{{v}}</button></div>
    <small>首字节从高位到低位，虚框为长度前缀</small>
    <div class="digits"><span v-for="(bit,i) in digits" :key="i" :class="i>=8-prefix?'flag':'value'">{{bit}}</span></div>
    <div class="stack"><div class="band"><span>十六进制编码</span><b>{{bytes}}</b></div></div>
    <div class="result" aria-live="polite">{{prefix===1?'只读本字节，去掉最低一位':('再读一个字节。'+(n%64)+' + '+(n>>6)+' × 64')}}，得到 {{n}}。</div>
    <small>127 与 128 一带演示一般整数。上方两份样例的文件版本为 5 和 6。</small>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
