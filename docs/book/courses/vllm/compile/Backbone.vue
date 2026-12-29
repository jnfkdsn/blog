<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0)
const row=computed(()=>[
  {req:"A 16 行，B 17 行",n:33,t:64,take:"15、32",out:"2 × 151936",answer:"A 收到 6602，B 收到 12095"},
  {req:"A 在位置 16 读入 6602",n:1,t:1,take:"0",out:"1 × 151936",answer:"A 收到 11，结束"}
][i.value])
</script>

<template>
<figure class="ve vc" data-demo="Backbone">
<div class="controls"><button v-for="(tag,j) in ['首批提示','下一批解码']" :key="tag" :aria-pressed="i===j" @click="i=j">{{tag}}</button></div>
<div class="flow" aria-live="polite">
 <div class="lane">{{row.req}}　·　有效 {{row.n}} 行</div>
 <div class="box">
 <strong class="label">Qwen3Model　编译范围</strong>
 <div class="stack"><span class="history" :style="{flex:row.n}"/><span v-if="row.t>row.n" class="dash" :style="{flex:row.t-row.n}"/></div>
 嵌入 → 28 层 → 末端归一化
 <span class="metric">隐藏表示 {{row.t}} × 2048</span>
 </div>
 <div class="lane">选第 {{row.take}} 行 → 词表分数 {{row.out}}</div>
 <div class="lane safe">{{row.answer}}</div>
</div>
<figcaption>绿色表示有效行，斜纹表示填充。下标从零开始，图中行宽按本批主干的规模归一化。</figcaption>
</figure>
</template>
