<script setup>
import { ref, computed } from 'vue'
const i=ref(0)
const rows=[
 ['空管线','旧函数包装','失效','函数可重新取得','默认运行前先使后代包装失效，无须删除函数。'],
 ['移出新常量','新常量包装','有效','常量已离开块','新常量没有使用者，脚本可以将它重新插入。'],
 ['删除旧常量','旧常量包装','失效','原定义已销毁','改接后确认没有剩余用途，显式删除旧常量。'],
 ['退出上下文作用域','模块包装','有效','模块仍在','撤销默认上下文，脚本仍然持有模块。']
]
const row=computed(()=>rows[i.value])
</script>

<template>
  <section class="bench device-plot" aria-label="从同一个模块出发，哪些对象还可访问">
    <strong>从同一个模块出发，哪些对象还可访问</strong>
    <div class="bar"><button v-for="(r,k) in rows" :key="k" :aria-pressed="i===k" @click="i=k">{{r[0]}}</button></div>
    <div class="flow"><div>Python · {{ row[1] }}<br><b>{{row[2]}}</b></div><div>底层 IR<br><b>{{row[3]}}</b></div></div>
    <div class="result" aria-live="polite">{{row[4]}}</div>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
