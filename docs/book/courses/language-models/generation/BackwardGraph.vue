<script setup>
import {ref, computed} from 'vue'
const mode = ref(3)
const rows = [
 ['保留计算图','保留前缀激活','沿原图回传','直接使用已保存的中间值。两个块共享的参数会收到两边的贡献。'],
 ['截断历史','只传值','到此为止','后块仍使用 KV 数值。对这两个目标而言，前块内部的记录可以释放，跨块贡献也一起丢失。'],
 ['手工反传','保留原图','交回边界导数','后块先对独立的 KV 输入求导。再把四份导数交给原图，第二次反传在同一批参数上累加。'],
 ['激活重算','保留输入与状态','重建所需激活','后块前向仍能读取 KV。前块内部的一部分激活不用一直保存，反向时按需重算，再把导数传回。']
]
const row=computed(()=>rows[mode.value])
</script>
<template>
<figure class="lm-fig back-graph">
  <div class="choices">
    <button v-for="(r,i) in rows" :key="i" :aria-pressed="mode===i" @click="mode=i">{{r[0]}}</button>
  </div>
  <div class="band" aria-live="polite">
    <div class="flow"><b>始甲</b><span>→</span><b>KV</b><span>→</span><b>乙甲</b></div>
    <div class="hold">{{row[1]}}</div>
    <div class="flow reverse" :class="{cut:mode===1}">
      <b>{{['前缀','断开','原图','重算'][mode]}}</b><span>{{mode===1?'×':'←'}}</span>
      <b>{{mode===1?'常量':'∂L/∂KV'}}</b><span>{{mode===1?'×':'←'}}</span><b>损失</b>
    </div>
    <strong>{{row[2]}}</strong> · {{row[3]}}
  </div>
  <figcaption>上排从左到右计算，下排从右到左求导。这里的两项损失都在后块。切换方式时，前向传出的键和值相同。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.flow{display:grid;grid-template-columns:1fr 20px 1.3fr 20px 1fr;align-items:center;text-align:center}
.flow b{color:var(--blue);background:var(--wash);border-radius:6px;padding:8px 0}
.hold{font-size:13px;margin:.6em 0;color:var(--quiet);border-left:2px solid var(--blue);padding-left:8px}
.reverse{margin-bottom:12px}
.reverse b{background:var(--faint);color:var(--teal);font-size:14px}
.cut b,.cut span{color:var(--amber)}
</style>
