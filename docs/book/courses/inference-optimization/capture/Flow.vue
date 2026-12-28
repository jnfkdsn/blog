<script setup>
import {ref} from 'vue'
import './panels.css'
const i=ref(1)
const stages=[
 ['取行','hidden 与 take','2 × 2048','从 4 行中选出两行，保持 take 指定的次序。'],
 ['均方','f → 平方 → 最后一维平均','2 × 1','把 2048 个分量归约成每行一个数。原始的 f 在另一条路径上仍然有用。'],
 ['归一化','f 与均方根倒数','2 × 2048','右侧的每个系数作用于左侧对应的一整行。f 的两条使用路径在这里汇合。'],
 ['增益','BF16 的 u 与 gain','2 × 2048','增益是图的第三个输入。两个位置共用它的 2048 个分量。'],
 ['词表','z 与 weight','2 × 151936','词表权重是第四个输入。每个位置独立得到 151936 个分数。']
]
</script>
<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">跟踪一个 FX 节点的输入与结果</div>
  <div class="controls"><button v-for="(s,k) in stages" :key="k" :aria-pressed="i===k" @click="i=k">{{s[0]}}</button></div>
  <div class="canvas">
   <div class="center" :class="{accent:i===0}">hidden 按 take 取行 → x → f</div>
   <div class="pair">
    <div :class="{lit:i===2}">↙ 保留 f<br>2 × 2048</div>
    <div :class="{lit:i===1||i===2}">↘ 均方 → 加 ε<br>→ 平方根倒数</div>
   </div>
   <div class="center" :class="{accent:i===2}">↘ 逐元素乘得到 u ↙</div>
   <div class="center" :class="{accent:i===3}">↓ 转回 BF16，乘 gain</div>
   <div class="center" :class="{accent:i===4}">↓ 线性变换，使用 weight</div>
  </div>
  <div class="result" aria-live="polite"><b>{{stages[i][1]}} → {{stages[i][2]}}</b><br>{{stages[i][3]}}</div>
 </div>
 <figcaption>图中省略 Python 对象的访问过程。点击计算阶段，观察哪些信息要从更早的节点或函数外面取得。</figcaption>
</figure>
</template>
<style scoped>.center{text-align:center;padding:5px 0}</style>
