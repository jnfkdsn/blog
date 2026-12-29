<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const r=ref(8)
const free=ref(8)
const need=computed(()=>r.value+1)
</script>
<template>
  <figure class="ve" aria-label="给八页旧历史和一行新输入分配容量">
    <div>池中有 17 张可分配页。已有八个命中页，另写一行需一张新页。假设没有额外预留。</div>
    <div class="controls space">
      <button type="button" @click="r=0;free=8">均有人持有</button>
      <button type="button" @click="r=8;free=8">刚全部释放</button>
      <button type="button" @click="r=8;free=9">再腾出一页</button>
    </div>
    <label>命中页中有 {{r}} 张在空闲队列
      <input v-model.number="r" type="range" min="0" max="8" />
    </label>
    <div class="tiles">
      <span v-for="n in 8" :key="n" :class="n<=8-r?'used':'evicted'">{{n<=8-r?'共享':'取回'}}</span>
    </div>
    <label>空闲总数 {{free}} 页
      <input v-model.number="free" type="range" min="8" max="9" />
    </label>
    <div class="box" aria-live="polite">需要 {{r}} + 1 = {{need}} 页　
      <b :class="need<=free?'label':'extra'">{{need<=free?'可入批，余 '+(free-need)+' 页':'少一页，本次不取回'}}</b>
    </div>
    <figcaption>这是容量推演。保持空闲总数不变而改变共享比例，表示在比较不同的池状态。只有取回的命中页和新页消耗当前的空闲名额。</figcaption>
  </figure>
</template>
