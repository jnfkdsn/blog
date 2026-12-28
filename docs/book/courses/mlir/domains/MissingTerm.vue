<script setup>
import {ref,computed} from 'vue'
const inf=ref(true), empty=ref(false)
const end=computed(()=>empty.value?7:-4)
</script>

<template>
  <section class="bench device-plot domain" aria-label="稠密循环和 CSR 在缺项处的浮点状态">
    <strong>只看第 2 列的那一次更新</strong>
    <div class="bar"><button :aria-pressed="!empty" @click="empty=false">第 0 行</button><button :aria-pressed="empty" @click="empty=true">空的第 1 行</button></div>
    <div class="bar">x[2]<button :aria-pressed="!inf" @click="inf=false">7</button><button :aria-pressed="inf" @click="inf=true">+∞</button></div>
    <small>各列处理后的累加值。虚框表示未执行更新。</small>
    <div v-for="skip in [false,true]" :key="String(skip)">
      {{skip?'CSR':'稠密'}} · 初值 {{empty?7:1}}
      <div class="cells" style="--n:5"><span v-for="j in 5" :key="j" :class="{edge:j===3&&!skip&&inf,empty:skip&&(empty||j!==1&&j!==4)}"><small>列 {{j-1}}</small>{{!skip&&inf&&j>=3?'NaN':j<4?7:end}}</span></div>
    </div>
    <div class="result" aria-live="polite">{{inf?'0 × (+∞) 产生 NaN。跳过这一项时，累加器还保持 7。':'0 × 7 为零，更新和跳过都留下 7。'}}</div>
  </section>
</template>

<style scoped>
@import './domains.css';
</style>
