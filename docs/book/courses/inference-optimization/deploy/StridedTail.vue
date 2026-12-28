<script setup>
import { ref, computed } from "vue"
import "./plots.css"
const mode=ref(0)
const addr=computed(()=>Array.from({length:8},(_,k)=>[k,k+4*Math.floor(k/4),2*k][mode.value]))
</script>

<template>
<figure class="runfig deploy-plot">
  <div class="frame">
    <div class="heading">同一块内存，三种读取方式</div>
    <div class="controls"><button v-for="(label,i) in ['连续读八项','只改行距','两个步幅都用']" :key="label" :aria-pressed="mode===i" @click="mode=i">{{label}}</button></div>
    <div class="note">源数组。两行，每行四个有效值。</div>
    <div v-for="i in [0,8]" :key="i" class="ticks" style="grid-template-columns:repeat(8,1fr)"><span v-for="k in 8" :key="k" :class="{yes:addr.includes(i+k-1)}">{{k%2?(i+k-1)/2+1:'·'}}</span></div>
    <div class="result" aria-live="polite">读出 {{addr.map(j=>j%2?'·':j/2+1).join('　')}}<br>{{mode===2?'逻辑值全部恢复。':mode===1?'读到了两行，列间的空位还在。':'第二行没有被访问。'}}</div>
  </div>
  <figcaption>示意图把实际的每行 2048 列缩为四列。点表示间隔，底色标出读到的地址。</figcaption>
</figure>
</template>
