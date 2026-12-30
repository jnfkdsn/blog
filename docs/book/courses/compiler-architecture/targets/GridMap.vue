<script setup>
import {computed,ref} from 'vue'
import Diagram from '../planning/Diagram.vue'
const j=ref(3),i=ref(1)
const a=[[28,0,-15,9,-6],[-48,1,11,-5,5]]
const off=computed(()=>5*i.value+j.value)
</script>
<template>
  <Diagram title="选择一个线程，沿着它访问的地址读程序">
    <div v-for="r in [0,1]" :key="r">
      <small>块 {{r}} · 线程号 0 到 7</small>
      <div class="threads">
        <button v-for="(_,q) in 8" :key="q" :class="{skip:q>=5}" :aria-label="'块 '+r+' 线程 '+q"
            :aria-pressed="i===r&&j===q" @click="i=r;j=q">{{q}}</button>
      </div>
    </div>
    <div class="sub">虚线框中的线程不访问三个数组。</div>
    <div class="boxes">
      <span v-for="r in [0,1]" :key="r" class="node">
        第 {{r}} 行的 Y
        <span class="out"><b v-for="(x,k) in a[r]" :key="k" :class="{mark:i===r&&j===k}">{{Math.max(x+k,0)}}</b></span>
      </span>
    </div>
    <div class="note" aria-live="polite">
      <template v-if="j<5">块 {{i}} 线程 {{j}}，读 C + {{4*off}} 字节和 b + {{4*j}} 字节。{{a[i][j]}} 加 {{j}}，激活后把 {{Math.max(a[i][j]+j,0)}} 写到 Y + {{4*off}} 字节。</template>
      <template v-else>{{j}} &gt; 4，直接转到返回处。若误写第 {{off}} 项，{{off<10?'会碰到下一行的有效位置。':'将越过输出末尾。'}}</template>
    </div>
  </Diagram>
</template>
<style scoped>
.threads,.out {display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:4px;margin:4px 0 10px}
.threads button{padding:6px 0}
.threads .skip{border-style:dashed;border-width:2px}
.out{grid-template-columns:repeat(5,minmax(0,1fr));font-size:.83rem;margin:6px 0 0;gap:1px}
.out b{border-radius:3px}
</style>
