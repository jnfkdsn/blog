<script setup>
import {computed, ref} from 'vue'
import './figures.css'
const q = ref(true), at = ref(0)
const map = {
  G:['递推与专家','Gated DeltaNet 读写矩阵和短卷积历史，更新残差。再对新表示路由，八位专家和共享分支一起更新残差。'],
  A:['全注意力与专家','全注意力读写逐位置 KV，输出门参与历史更新。随后仍执行本层的 MoE。'],
  M:['Mamba-2','短卷积和状态空间递推各有自己的历史。本层没有专家。'],
  E:['LatentMoE','在 4096 维上打分。选出的 22 位专家各读 1024 维，共享分支读 4096 维。没有新的时序状态。'],
  '*':['全注意力','全注意力读写逐位置 KV。下一层继续做专家更新。']
}
const types = computed(()=> q.value ? 'GGGA'.repeat(10) : 'MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME')
const current = computed(()=>map[types.value[at.value]])
function show(flag){ q.value = flag; at.value=0 }
</script>
<template>
  <figure class="exp-figure">
    <strong>两份主干中的历史更新与专家层</strong>
    <div class="controls">
      <button :aria-pressed="q" @click="show(true)">Qwen3.6</button>
      <button :aria-pressed="!q" @click="show(false)">Nemotron 3 Super</button>
    </div>
    <div class="strip layer-grid" aria-hidden="true">
      <span v-for="(type,i) in types" :key="i" class="tile" :class="{on:i===at,near:i!==at&&('A*'.includes(type))}">{{type}}</span>
    </div>
    <div>{{q?'G 递推与专家 · A 全注意力与专家':'M 递推 · E 专家 · * 全注意力'}} · 每行 8 层</div>
    <label class="range">选取层号 {{at}} / {{types.length-1}}
      <input v-model.number="at" type="range" min="0" :max="types.length-1">
    </label>
    <div class="controls">
      <button @click="at=q?3:7">首次全注意力</button>
      <button @click="at=q?0:1">首次专家计算</button>
    </div>
    <div aria-live="polite" class="summary"><strong>第 {{at}} 层 · {{current[0]}}</strong><br>{{current[1]}}</div>
    <figcaption>文本主干按行从左向右读。高亮当前层，另标出全注意力。图中不含额外预测头。</figcaption>
  </figure>
</template>
<style scoped>
.layer-grid{grid-template-columns:repeat(8,minmax(0,1fr))}
.layer-grid .tile{padding:.08rem 0;font-weight:600}
</style>
