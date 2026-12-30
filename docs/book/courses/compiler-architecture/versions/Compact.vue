<script setup>
import { computed, ref } from 'vue'
import Diagram from '../planning/Diagram.vue'
const bits = ref([1,0,1,1,0,0,0])
const rank = computed(() => bits.value.reduce((a, b) => [...a, a[a.length-1] + b], [0]))
const count = computed(() => rank.value[7])
const selected = computed(() => bits.value.flatMap((x,i) => x ? [i] : []))
</script>
<template>
  <Diagram title="七行输入固定不动，点按行号改变筛选条件">
    <div class="sub">上排为原行号，下排为这一行之前的入选数</div>
    <div class="bits">
      <button v-for="(bit,i) in bits" :key="i" :aria-label="'选择第 '+i+' 行'" :aria-pressed="!!bit" @click="bits[i]=1-bit">{{i}}</button>
      <span v-for="(bit,i) in bits" :key="'p'+i" :class="{mark:bit}">{{rank[i]}}</span>
    </div>
    <div class="switches">
      <button @click="bits=bits.map(()=>0)">全不选</button>
      <button @click="bits=bits.map(()=>1)">全部选中</button>
    </div>
    <div class="sub">按七行分配，每格标出写入它的原行号</div>
    <div class="bits">
      <span v-for="j in 7" :key="j" :class="j<=count?'mark':'faint'">{{selected[j-1] ?? '·'}}</span>
    </div>
    <div class="note" aria-live="polite">L = {{count}}。有效数据 {{count*8}} 字节，预留 56 字节。{{count===7?'这次恰好用完。': '点号表示没有交付给读取者的空间。'}}</div>
  </Diagram>
</template>
<style scoped>
.bits { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); gap:4px; margin:9px 0 15px; }
.bits > * { border-radius:6px; padding:6px 0; text-align:center; border:1px solid var(--art-line); }
.bits .faint {border-style:dashed;}
</style>
