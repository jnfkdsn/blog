<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(1)
const names=['64 行基线','加 33 行','最大 32 行','只开融合','显式改形状']
const keys=[['0c93b6bb3d','354de723b7','6fe1652fd4'],['794499f003','ebb8b84e04','6fe1652fd4'],['65c019948f','dc2b8fafca','6fe1652fd4'],['c1699167e5','9abb18729e','6fe1652fd4'],['c1699167e5','9abb18729e','d3bd0cba95']]
const base=computed(()=>i.value>=3?3:0)
</script>

<template>
<figure class="ve vc" data-demo="Identities">
<div class="controls"><button v-for="(v,j) in names" :key="v" @click="i=j" :aria-pressed="i===j">{{v}}</button></div>
<div class="dim">左列 {{names[base]}}　→　右列 {{names[i]}}</div>
<div class="flow" aria-live="polite"><div class="lane" v-for="(s,k) in ['后端目录','AOT 目录','分段图文件摘要']" :key="k" :class="keys[i][k]===keys[base][k]?'safe':'warn'">
 <strong>{{s}}　{{keys[i][k]===keys[base][k]?'相同':'变化'}}</strong>
 <div class="tags code"><span>{{keys[base][k]}}</span><span>→</span><span>{{keys[i][k]}}</span></div>
</div></div>
<figcaption>仅列出前十位便于辨认。后两项实验用独立的缓存根目录。文件摘要由实验另算，未参与引擎的查找。</figcaption>
</figure>
</template>
