<script setup>
import { ref, computed } from 'vue'
const same = ref(false)
const keys = computed(() => same.value ? ['entry → end','entry → end'] : ['take → end','skip → end'])
</script>

<template>
  <section class="bench">
    <div class="bar">
      <button :aria-pressed="!same" @click="same=false">经过两个中间块</button>
      <button :aria-pressed="same" @click="same=true">直接跳到同一块</button>
    </div>
    <small>固定 %c 为真，试取 %x = 120。实际只传 7。</small>
    <div class="flow">
      <div v-for="(key,i) in keys" :key="i">
        {{same?'后继 '+i:(i?'假侧':'真侧')}}　传 {{i?'%x':'7'}}<br>
        <span class="mono">{{key}}</span><br>
        <b>{{same||!i?'已标记':'未标记'}}</b> · {{i?(same?'合入 ⊤':'跳过'):'合入 B'}}
      </div>
    </div>
    <div class="result" aria-live="polite">合流参数 %r　<b>{{same?'B ⊔ ⊤ = ⊤':'B'}}</b><br>
      {{same?'两个后继位置查询同一个键，假侧的值也参与合流。':'两个键可以分别记录可执行性。'}}
    </div>
  </section>
</template>

<style scoped>
@import '../rewriting/workbench.css';

</style>
