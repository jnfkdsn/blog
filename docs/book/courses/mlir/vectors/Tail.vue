<script setup>
import { ref,computed } from 'vue'
const n=ref(11)
const end=computed(()=>n.value-n.value%4)
const chunks=computed(()=>Array.from({length:Math.ceil(n.value/4)},(_,i)=>4*i))

</script>

<template>
  <section class="bench" aria-label="每块带掩码与单独收尾">
    <div class="bar"><label>长度 N = {{n}}<input type="range" min="0" max="16" v-model.number="n"></label></div>
    <div class="arrays">
      <div>
        <b>每块带掩码</b>
        <div class="matrix" style="--n:4">
          <span v-for="p in chunks.length*4" :key="p" :class="p<=n?'hit':'off'">{{p<=n?p-1:'填充'}}</span>
        </div>
      </div>
      <div>
        <b>分开处理</b>
        <div class="matrix" style="--n:4">
          <span v-for="p in n" :key="p" :class="p<=end?'hit':'alt'">{{p-1}}</span>
        </div>
      </div>
    </div>
    <small>数字是下标，实框每行对应一次向量计算。右图虚框各自执行一次标量计算。</small>
    <div class="result" aria-live="polite">左边 {{chunks.length}} 次向量计算，右边 {{end/4}} 次向量计算和 {{n-end}} 次标量计算。两边都写 {{n}} 项。</div>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
