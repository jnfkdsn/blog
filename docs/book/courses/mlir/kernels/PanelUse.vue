<script setup>
import {computed,ref} from 'vue'
const pair=ref(true), k=ref(2), second=ref(false)
const a=[[2,-1,3,1,4],[1,2,0,-2,3]], b=[[1,2,0,-1],[3,1,2,4],[2,-2,3,1],[-1,3,2,0],[5,4,-1,2]]
const hs=computed(()=>pair.value?[0,1]:[+second.value])
function before(i,j){
 let x=[[7,1,-2,3],[-3,2,5,1]][i][j]
 for(let t=0;t<k.value;t++)x+=a[i][t]*b[t][j]
 return x
}
</script>

<template>
  <section class="bench device-plot domain study" aria-label="依次更新两行和在同一步更新两行的操作数复用">
    <div class="bar"><button v-for="s in [true,false]" :key="String(s)" :aria-pressed="pair===s" @click="pair=s">{{s?'双行 pair':'单行 single'}}</button><button v-if="!pair" @click="second=!second">换一行</button></div>
    <div class="line"><label>k = {{k}}<input v-model.number="k" type="range" min="0" max="4"></label></div>
    <small>向量加载取 B[k, :]，当前 k = {{k}}</small>
    <div class="cells" style="--n:4"><div v-for="(x,j) in b[k]" :key="j" class="on">{{x}}</div></div>
    <div v-for="i in hs" :key="i" class="plot"><small>第 {{i}} 行（从 0 编号）　广播 {{a[i][k]}}，加到原来的四个分量</small>
    <div class="cells" style="--n:4"><div v-for="(x,j) in b[k]" :key="j"><small>{{before(i,j)}} {{a[i][k]*x<0?'−':'+'}} {{Math.abs(a[i][k]*x)}}</small><b>{{before(i,j)+a[i][k]*x}}</b></div></div></div>
    <div class="result" aria-live="polite">更新完两行的全部五项，需要加载 B 向量 {{pair?5:10}} 次，同时保留 {{hs.length}} 个累加向量。</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
