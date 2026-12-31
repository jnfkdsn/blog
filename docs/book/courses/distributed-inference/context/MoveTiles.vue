<script setup>
import "./context.css"
import { ref, computed } from "vue"
const i=ref(0)
const scope=(r,k)=>i.value===2?r===k:r===i.value&&k!==r
const vol=computed(()=>[52,56,108][i.value])
</script>

<template>
  <figure class="di cp" data-demo="MoveTiles">
    <div class="choose"><button v-for="(s,j) in ['秩 0 发出的数据','秩 1 发出的数据','留在本地']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="legend">每格是一组位置与一组头的交集。突出本次选择的内容。</div>
    <div class="matrix" style="grid-template-columns:1fr 1fr 1fr">
    <span>来源 / 目标</span><span>偶 · 秩 0</span><span>奇 · 秩 1</span>
    <template v-for="r in [0,1]" :key="r"><span>头 {{r?'4–7':'0–3'}}</span><span v-for="k in [0,1]" :key="k" :class="scope(r,k)?(k===r?'blue':'orange'):''">{{k?52:56}} U</span></template>
    </div>
    <div class="readout" aria-live="polite">{{vol}} U = {{vol*28672}} B · {{i===2?'没有跨秩，仍可能需要重排。':'一次交换分 28 层完成。'}}</div>
    <figcaption>U 表示一个位置的一个头在全部层的键值。每一列才是迁移完成后的一个完整时间分片。</figcaption>
  </figure>
</template>
