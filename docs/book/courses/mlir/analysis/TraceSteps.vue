<script setup>
import { ref, computed } from 'vue'
const step = ref(8)
const at = ref(0)
const lines = computed(()=>[
  ['初次观察','empty','Watch 在初始化时抄下一份读数，同时为自己登记依赖。'],
  ['use · andi','multiple','入口送来 32。按位与的转移读到的左侧保证整除。'],
  ['notify 1','multiple','Watch 被唤起。在它读数的这一刻，头部状态仍为 M。'],
  ...(step.value===8?[
    ['notify 2','any','加入回边的贡献，Watch 读到了更大的集合。'],
    ['use · andi','any','按位与被重新访问。先前“余数一定为零”的保证已不能成立。']
  ]:[]),
  ['队列排空',step.value===8?'any':'multiple',step.value===8?'输入为真时结果为 8，不能替换成零。':'回边也送来 16 的倍数，合流未使状态再次上升。']
])
const here=computed(()=>lines.value[at.value])
</script>

<template>
  <section class="bench">
    <div class="bar">步长
      <button v-for="n in [8,16]" :key="n" :aria-pressed="step===n" @click="step=n;at=0">{{n}}</button>
    </div>
    <div class="mono">32 → t ← t + {{step}}</div>
    <div class="flow" aria-live="polite"><div>读数位置<br><b>{{here[0]}}</b></div><div>此时的 t<br><b>{{here[1]}}</b></div></div>
    <div class="bar">
      <button :disabled="!at" @click="at--">上一项</button>
      <button :disabled="at===lines.length-1" @click="at++">下一项</button>
      <button @click="at=0">从头看</button> {{at+1}} / {{lines.length}}
    </div>
    <div class="result" role="status">{{here[2]}}</div>
    <small>截取求解时的读数。两次读数之间还可能执行其他工作项。</small>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';
.bench button:disabled{opacity:.6;cursor:default}
</style>
