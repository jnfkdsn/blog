<script setup>
import "./decode.css"
import { ref, computed } from "vue"
const step=ref(1)
const names=['下投影','分行求和','本地归一化','投影前收集']
const rows=[
 ['A 贡献 2 · B 贡献 7','A 贡献 5 · B 贡献 4'],
 ['A　10 + 2 + 5 = 17','B　20 + 7 + 4 = 31'],
 ['归一化 A，保留 A','归一化 B，保留 B'],
 ['A′、B′ → 左半组头','A′、B′ → 右半组头']
]
const notes=['两边都有两行。每一行还缺对方的贡献。','秩 0 交出 7，秩 1 交出 5。两行各加一次残差。','各读本行全部隐藏分量。残差原值仍在原处。','两边都有归一化后的两行。下一次残差相加仍然各管一行。']
const message=computed(()=>notes[step.value])
</script>
<template>
  <figure class="di" data-demo="RowShard">
<div class="choose"><button v-for="(n,i) in names" :key="n" :aria-pressed="i===step" @click="step=i">{{ n }}</button></div>
<div class="pair"><div v-for="r in [0,1]" :key="r" :class="{active:step===1||step===2}"><strong>秩 {{r}}</strong><br>{{ rows[step][r] }}</div></div>
<div class="readout" aria-live="polite">{{message}}</div>
<figcaption>每行只展示一个隐藏分量，残差分别为 10、20。A′ 与 B′ 代表整行归一化后的向量。</figcaption>
  </figure>
</template>
