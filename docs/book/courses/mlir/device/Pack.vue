<script setup>
import { ref, computed } from 'vue'
const sunk = ref(false)
const field = ref(6)
const desc=['分配指针','数据指针','偏移','长度','步长']
const args=computed(()=>['N',...desc.map(k=>'dx '+k),...(sunk.value?[]:['补位值','加数 1','除数 4']),...desc.map(k=>'dy '+k)])
const ptr=computed(()=>args.value[field.value].endsWith('指针'))
const type=computed(()=>ptr.value?'设备地址':args.value[field.value]==='补位值'?'f32':'i64')
function pick(value){sunk.value=value;field.value=Math.min(field.value,args.value.length-1)}
</script>

<template>
  <section class="bench device-plot" aria-label="设备入口的实参位置">
    <strong>设备入口的实参位置</strong>
    <div class="bar"><button v-for="(s,k) in ['直接抽离','常量下沉']" :key="s" :aria-pressed="sunk===!!k" @click="pick(!!k)">{{s}}</button></div>
    <small>每个格子是指针数组的一项。试着保持编号 6，来回切换。</small>
    <div class="cells" style="--n:3">
      <button v-for="(a,i) in args" :key="i" :aria-pressed="field===i" @click="field=i"><small>{{i}}</small>{{a}}</button>
    </div>
    <div class="stack"><div class="band">params[{{field}}] <small>指向宿主字段的地址</small></div><div class="band on">↓ {{args[field]}} <small>按 {{type}} 传值，{{type==='f32'?4:8}} 字节</small></div></div>
    <div class="result" aria-live="polite">{{args.length}} 项。设备入口的 param_{{field}} 接收{{args[field]}}。{{ptr?'参数值本身也是地址。':'这里传的是一个标量。'}}</div>
  </section>
</template>

<style scoped>
@import './devices.css';
</style>
