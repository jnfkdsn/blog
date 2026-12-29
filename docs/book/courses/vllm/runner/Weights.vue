<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const size=ref(4), rank=ref(2)
const count=computed(()=>Math.max(1,8/size.value))
const shard=computed(()=>Math.floor(rank.value/Math.max(1,size.value/8)))
const q=computed(()=>2048/size.value)
const k=computed(()=>count.value*128)
function change(i){size.value=i;rank.value=Math.min(rank.value,i-1)}
</script>

<template>
<figure class="ve" data-demo="Weights">
<div class="controls"><button v-for="n in [1,2,4,8,16]" :key="n" :aria-pressed="size===n" @click="change(n)">TP {{n}}</button></div>
<label>进程号 {{rank}} ／ {{size-1}}<input type="range" aria-label="张量并行进程号" min="0" :max="size-1" :disabled="size===1" v-model.number="rank"/></label>
<div aria-live="polite">
<div class="subtitle"><b>原始 K 权重 · 全局头号</b><span>{{size===16?'相邻两进程共享一个头':'按头连续划分'}}</span></div>
<div class="tiles"><span v-for="n in 8" :key="n" :class="{used:Math.floor((n-1)/count)===shard,chosen:Math.floor((n-1)/count)===shard}">{{n-1}}</span></div>
<div class="box">读取 K 的第 {{shard*k}}–{{(shard+1)*k-1}} 行<br/>写入本地 QKV 的第 <b class="label">{{q}}–{{q+k-1}}</b> 行</div>
<div class="strip" style="height:32px;line-height:32px;color:var(--paper);text-align:center"><span class="solid" :style="{flex:q}">Q {{q}}</span><span class="history" :style="{flex:k}">K {{k}}</span><span class="accent" :style="{flex:k}">V {{k}}</span></div>
</div><figcaption>按本模型头数推算。颜色条的宽度表示本地权重的输出行数。TP 1 可与真实权重比较，其他选项为分片推演。</figcaption>
</figure>
</template>
