<script setup>
import { ref, computed } from 'vue'
const dialect=ref(false),passes=ref(true),loose=ref(false)
const msg=computed(()=> {
  if(!dialect.value&&!loose.value)return '输入解析停止。方言未注册。'
  if(!passes.value)return '管线解析停止。找不到 my-expand。'
  if(!dialect.value)return '展开停止。缺少静态操作定义。'
  return '展开并折叠成功，返回 24。'
})
</script>

<template>
  <section class="bench device-plot" aria-label="为同一份移动程序选择加载入口">
    <strong>为同一份移动程序选择加载入口</strong>
    <div class="bar"><label><input type="checkbox" v-model="dialect">方言入口</label><label><input type="checkbox" v-model="passes">Pass 入口</label></div>
    <div class="bar"><label><input type="checkbox" v-model="loose">允许未注册方言</label></div>
    <div class="stack"><div class="band"><span>读取输入</span><b>{{dialect?'静态定义':loose?'通用结构':'缺少方言'}}</b></div>
    <div class="band"><span>Pass 登记表</span><b>{{passes?'有 my-expand':'无 my-expand'}}</b></div></div>
    <div class="result" aria-live="polite">{{msg}}</div>
    <small>输入为 small.mlir，管线固定为 my-expand 后接 canonicalize。</small>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
