<script setup>
import '../gpu/panels.css'
import {computed,ref} from 'vue'
const input=ref(10),wrong=ref(false)
const end=computed(()=>4.75+input.value/8)
const used=computed(()=>wrong.value?end.value:input.value)
</script>
<template>
<figure class="ker pieces">
 <div class="panel">
  <div class="top">两行块的计算依赖<span class="label">两次写入为 3 和 4</span></div>
  <label class="line">入口 {{input}}<input type="range" min="0" max="20" step="2" v-model.number="input"></label>
  <div class="metrics"><span>块内输出<b>3，4.75</b></span><span>出口的新增量 J<b>4.75</b></span></div>
  <div class="flow">前块传来 {{input}}　→　{{input}} / 8 + 4.75　→　传给后块 {{end}}</div>
  <div class="options"><button @click="wrong=false" :aria-pressed="!wrong">用入口读出</button><button @click="wrong=true" :aria-pressed="wrong">误用出口读出</button></div>
  <div class="line">第 1 行<b>3 + {{used}} / 2 = {{3+used/2}}</b></div>
  <div class="line">第 2 行<b>4.75 + {{used}} / 8 = {{4.75+used/8}}</b></div>
  <div class="answer" :class="{wrong}" aria-live="polite">逐行参照为 {{3+input/2}} 和 {{end}}。{{wrong?'出口包含了第二次写入，第一行也受到它的影响。':'入口只带来块开始前的贡献。'}}</div>
 </div>
 <figcaption>改变入口，观察最上面两项为什么不变。误用出口时，状态传播本身仍然正确，只有本块读出发生了变化。</figcaption>
</figure>
</template>
<style scoped>
.flow{padding:8px 0;border-top:1px solid var(--edge);border-bottom:1px solid var(--edge);text-align:center}
.wrong{background:var(--warm);color:var(--amber)}
</style>
