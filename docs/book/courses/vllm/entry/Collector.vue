<script setup>
import { ref, computed } from 'vue'
import './entry.css'
const i = ref(4)
const rows = [
  ['收到 882',' time',[]],
  ['取走首项','',[' time']],
  ['收到 11',',',[' time']],
  ['收到 304',', in',[' time']],
  ['收到 264',', in a',[' time']],
  ['再次取走','',[' time',', in a']]
]
const now = computed(()=>rows[i.value])
</script>

<template>
  <figure class="ve" aria-label="慢读时重建收集器里的待取增量">
    <div class="dim">选择前端事件，查看处理之后的状态</div>
    <div class="controls"><button v-for="(item,j) in rows" :key="j" type="button" :aria-label="(29+j)+' '+item[0]" :aria-pressed="i===j" @click="i=j">{{ 29+j }}</button></div>
    <div aria-live="polite">
      <b class="focus">{{ now[0] }}</b>　{{ i===0?'首次读取':i===5?'消费协程恢复':'消费协程暂停' }}
      <div class="pair">
        <div class="box">待取的 DELTA<div class="mono extra">{{ now[1]?JSON.stringify(now[1]):'空' }}</div><div class="dim">{{ now[1]?'事件置位':'事件复位' }}{{ i===4?' · 已结束':'' }}</div></div>
        <div class="box">已交给消费者<div v-for="part in now[2]" :key="part" class="mono label">{{ JSON.stringify(part) }}</div><span v-if="!now[2].length" class="dim">暂无</span></div>
      </div>
    </div>
    <figcaption>按本次增量模式的收包和读取次序，依照收集器实现推演内部状态。事件 31–33 对应三次接收，事件 34 一次取走。</figcaption>
  </figure>
</template>
