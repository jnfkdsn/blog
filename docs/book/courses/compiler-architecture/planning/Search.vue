<script setup>
import { ref, computed } from 'vue'
import Panel from './Diagram.vue'
const dual = ref(false)
const limit = ref(2)
const queue = computed(() => ['M B A (9)', 'M T (8) · M D + A (11)', 'M D + A (11)', dual.value ? '空' : '整层库 (5)', '空'][limit.value])
const best = computed(() => !limit.value ? '原图 · 9' : limit.value >= 3 && !dual.value ? '整层库 · 5' : 'M T · 8')
</script>

<template>
  <Panel title="探索预算与已经找到的最低代价">
    <div class="switches">
      <button :aria-pressed="!dual" @click="dual=false">返回 Y</button>
      <button :aria-pressed="dual" @click="dual=true">返回 C 和 Y</button>
    </div>
    <div class="rail">最多出队
      <button v-for="i in [0,1,2,3,4]" :key="i" :aria-pressed="limit===i" @click="limit=i">{{i}}</button>
    </div>
    <div class="row"><span>已展开</span><span>{{ ['M B A','M T','M D + A',...(dual?[]:['整层库'])].slice(0,limit).join(' → ') || '尚未开始' }}</span></div>
    <div class="row"><span>队列</span><span>{{queue}}</span></div>
    <div class="row"><span>当前答案</span><strong class="mark">{{best}}</strong></div>
    <div class="note" aria-live="polite">{{ limit < 3 ? '试着把预算调到 3，让代价 11 的程序得到一次机会。' : dual ? '整层库无法单独交付 C。逆向识别只找到了已有的原图。' : '第三次展开已经发现整层库。即使它还没出队，答案也已更新。' }}</div>
  </Panel>
</template>
