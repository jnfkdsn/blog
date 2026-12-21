<script setup>
import {ref,computed} from 'vue'
import './figures.css'
// credit.py, conv_eps = 1e-5. Norms at the concatenated vector, before splitting.
const records = [
  [3, [2,11,15,24], '0.65263', '0.0000501'],
  [6, [3,8,20,25], '0.64419', '0.0000607'],
  [9, [3,7,20,23], '0.61859', '0.0000185'],
  [12,[1,9,13,33], '2.48242', '0.06039']
]
const selected = ref(2)
const row = computed(()=>records[selected.value])
const direct = computed(()=>row.value[0]===12)
</script>

<template>
  <figure class="exp-figure credit">
    <strong>从位置 12 的损失反查表项</strong>
    <div class="controls">
      <button v-for="([pos],i) in records" :key="pos" :aria-pressed="i===selected" @click="selected=i">位置 {{pos}}</button>
    </div>
    <div class="tile on">末行交叉熵 → 词表投影 → 残差相加</div>
    <div class="branches">
      <div>↓<div class="tile">SiLU → 短卷积<br>系数 a<sub>{{3-selected}}</sub> → RMSNorm</div>↓</div>
      <div :class="{muted:!direct}">{{direct?'↓':'　'}}<div :class="['tile',{near:direct}]">直接相加<br>{{direct?'另加一份 p':'只通往位置 12'}}</div>{{direct?'↓':'　'}}</div>
    </div>
    <div class="tile on">位置 {{row[0]}} 的门控输出 u 收到梯度</div>
    <div class="branches">
      <div>↓<div class="tile">值 v → 值投影<br>回到 e 的梯度长度<br><b>{{row[2]}}</b></div>↓</div>
      <div>↓<div class="tile">门 α → 键投影<br>回到 e 的梯度长度<br><b>{{row[3]}}</b></div>↓</div>
    </div>
    <div class="tile on">两路向量相加，按查表时的顺序切分</div>
    <div class="strip">
      <div v-for="(addr,i) in row[1]" :key="addr" class="tile" :class="{near:addr===20}">
        头 {{i+1}}<br>↓<br>行 {{addr}}
      </div>
    </div>
    <div class="summary" aria-live="polite">{{row[1].includes(20)?'位置 6 和 9 都读第 20 行。第三段的两个分量分别在表内累加。':direct?'末行多了一条直接路径。门的梯度可以绕开卷积前的归一化。':'位置 3 经短卷积到达末行。它没有读取第 20 行。'}}</div>
    <figcaption>箭头沿梯度回传方向。只画通向记忆表的路径，省去主干和查询分支。数值来自稳定项为 0.00001 的实验，两个长度不能直接相加。</figcaption>
  </figure>
</template>

<style scoped>
.credit{text-align:center}
.credit .controls{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.25rem}
.credit .controls button{padding:.36rem 0;font-size:.8rem}
.branches{display:grid;grid-template-columns:1fr 1fr;gap:.45rem;align-items:stretch}
.branches>div{display:grid;grid-template-rows:auto 1fr auto}
.credit .tile{padding:.4rem .16rem}
.credit .tile b{color:var(--vp-c-brand-1)}
.strip{grid-template-columns:repeat(4,minmax(0,1fr))}
.credit .tile:not(.on,.near){color:var(--vp-c-text-1)}
.credit .muted .tile{border-style:dashed;color:var(--vp-c-text-2)}
.credit .summary,.credit figcaption{text-align:left}
@media(max-width:520px){.credit .tile{font-size:.82rem}}
</style>
