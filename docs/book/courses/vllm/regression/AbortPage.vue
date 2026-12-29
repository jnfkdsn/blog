<script setup>
import './regression.css'
import { ref, computed } from 'vue'
const k=ref(2)
const stages=[
 ['安排旧请求','旧请求','旧请求','旧请求','计划 14 在途，旧请求位置 32 写入槽 144。'],
 ['取消','可分配','可分配','可分配','旧请求的三个引用已解除，队列里仍有计划 14。'],
 ['同名重试','可分配','可分配','重试','计划 15 取得页 9、10、11。新位置 0 使用槽 144。'],
 ['旧结果到达','可分配','可分配','重试','旧批给出 220，交付集合为空。当前在途的是计划 15。'],
 ['强制复用首页','新输入','可分配','可分配','排空并调整空闲队列以后，第三条提示的第一项写槽 112。']]
const row=computed(()=>stages[k.value])
</script>

<template>
<figure class="ve vc gen rgx" data-demo="AbortPage">
<div class="controls"><button v-for="([s],i) in stages" :key="s" :aria-pressed="k===i" @click="k=i">{{s}}</button></div>
<div class="lanes"><div v-for="i in 3" :key="i" :class="{active:row[i]!=='可分配'}">页 {{i+6}}<br>{{row[i]}}</div></div>
<div aria-live="polite" class="readout">{{row[4]}}</div>
<figcaption>取自异步 Guard 的主机记录。只画旧提示用过的三页。「可分配」表示没有在用引用，仍然可能命中缓存。</figcaption>
</figure>
</template>
