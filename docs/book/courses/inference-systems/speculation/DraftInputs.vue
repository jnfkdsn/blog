<script setup>
import {ref} from 'vue'
import '../recovery/trace.css'
const stage=ref(1)
const steps=['只读完 s','已选 u','又选 v','验证改选 b']
const rows=[
  ['Medusa','末层表示','并行头给 v、w','两头分数不变','预测 w 未读 v','两头仍只依赖 s'],
  ['EAGLE','末层特征','等 u','预测特征 → v','特征和 v → w','丢弃读过 v 的特征'],
  ['EAGLE-3','多层融合','等 u','草稿状态 → v','状态和 v → w','丢弃读过 v 的状态'],
  ['串接 MTP','主干表示','等 u','模块一 → v','模块二读 v → w','模块二须改用 b 重算'],
  ['DSpark','多层条件','等 u','并算基础分数，修正选 v','用 v 修正 w','基础分数未读 v，偏置须改用 b']
]
const tips=[
  '主干给出 u 的分布。Medusa 可以同时给出更远位置的分数，还不知道实际会选哪个 u。',
  'u 已经确定。EAGLE 类模型和串接 MTP 还要等 v 才能沿此分支推到 w。DSpark 此时已算过 w 的基础分数。',
  'v 只是提议。换一个 v，EAGLE、EAGLE-3 和串接 MTP 的后续状态会变。DSpark 的 w 改变的是相邻词修正。',
  '目标已经读过 u，拒绝 v 后补出 b。只把 s、u 的目标历史留给下一轮，b 待输入。旧的 w 不能当作 b 后的新预测直接提交。'
]
</script>

<template>
  <figure class="restore-fig">
    <strong>同一条草稿路径，哪些预测必须等前一项</strong>
    <div class="opts">
      <button v-for="(label,i) in steps" :key="label" @click="stage=i" :aria-pressed="stage===i">{{label}}</button>
    </div>
    <div class="cells trail">
      <span class="teal">前缀 s</span>
      <span :class="stage>=1?'teal':'blue'">{{stage===0?'待选 u':'确定 u'}}</span>
      <span :class="stage===3?'gold':'blue'">{{stage===3?'v 换 b':stage===2?'提议 v':'待选 v'}}</span>
      <span :class="stage===3?'gold':'blue'">{{stage===3?'舍弃 w':'后续 w'}}</span>
    </div>
    <div v-for="r in rows" :key="r[0]" class="flow">
      <div><b>{{r[0]}}</b><small>{{r[1]}}</small></div>
      <div class="track">
        <span v-for="i in 3" :key="i" :class="i-1===stage?'teal':i-1<stage?'blue':'future'">{{r[i+1]}}</span>
      </div>
      <div v-if="stage===3" class="gold loss">{{r[5]}}</div>
    </div>
    <div class="note" aria-live="polite">{{tips[stage]}}</div>
    <figcaption>横向三格依次对应读完 s、选出 u、选出 v。浅色虚线表示尚未进行的阶段。这里画的是信息依赖，格宽不代表耗时。MTP 画两个预测深度，DSpark 取本文的 Markov 版本。</figcaption>
  </figure>
</template>

<style scoped>
.trail span{font-size:.83rem}
.flow{display:grid;grid-template-columns:7.3rem minmax(0,1fr);gap:.25rem .4rem;align-items:center;margin:.55rem 0}
small{display:block;color:var(--vp-c-text-2)}
.track{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.24rem;align-self:stretch}
.track span,.loss{display:flex;align-items:center;justify-content:center;border-radius:.38rem;padding:.3rem .22rem;font-size:.8rem;text-align:center;line-height:1.42}
.future{border:1px dashed var(--vp-c-divider);color:var(--vp-c-text-2)}
.loss{grid-column:2}
@media(max-width:620px){
 .flow{grid-template-columns:1fr}
 .flow small{display:inline;margin-left:.6rem}
 .loss{grid-column:1}
}
</style>
