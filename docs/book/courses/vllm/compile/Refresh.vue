<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(1)
const r=computed(()=>[
 ['pair0 · B 末行','B',16,'2、3',17,48,'PIECEWISE'],
 ['pair1 · A 续写','A',16,'1、3',17,48,'FULL'],
 ['one0 · D 提示','D',0,'3',1,48,'PIECEWISE'],
 ['one1 · D 续写','D',1,'3',2,49,'FULL'],
 ['next0 · 新请求','A 的扩展',16,'1、3',17,48,'FULL']][i.value])
</script>

<template>
<figure class="ve vc" data-demo="Refresh">
<div class="controls"><button v-for="(s,j) in ['B 末行','A 续写','D 提示','D 续写','命中 A']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<strong>{{r[0]}}　{{r[6]}}</strong>
<div class="grid" aria-live="polite">
 <div class="lane"><div class="dim">位置缓冲 · 地址 1</div><span class="metric">{{r[2]}}</span></div>
 <div class="lane"><div class="dim">长度缓冲 · 地址 2</div><span class="metric">{{r[4]}}</span></div>
 <div class="lane"><div class="dim">页表缓冲 · 地址 3</div><span class="metric">[{{r[3]}}]</span></div>
 <div class="lane"><div class="dim">写槽缓冲 · 地址 4</div><span class="metric">{{r[5]}}</span></div>
</div>
<div class="box">第 0 层 KV · 地址 5 · 物理页 3<div class="tiles"><span v-for="k in 16" :key="k" :class="{chosen:k+47===r[5]}">{{47+k}}</span></div>本次由 {{r[1]}} 写入槽 {{r[5]}}</div>
<figcaption>地址是对进程内 data_ptr() 的顺序编号。只展示所选请求的有效条目和一个写位置。缓冲区的地址编号与页号各自独立。</figcaption>
</figure>
</template>
