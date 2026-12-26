<script setup>
import { computed,ref } from 'vue'
import './panels.css'
const n=ref(97), t=ref(32), lane=ref(0)
const owner = computed(()=>lane.value%t.value)
const held = computed(()=>Array.from({length: n.value},(_,i)=>i).filter(x=>x%t.value===owner.value))
</script>
<template>
  <figure class="ker own">
    <div class="panel">
      <div class="top">列号怎样分给线程<span class="label">一行一个块 · 列号从 0 开始</span></div>
      <div class="options"><button v-for="a in [32,128]" :key="a" :aria-pressed="t===a" @click="t=a;lane=owner">{{a}} 个线程</button></div>
      <label class="line">有效列数 <input type="range" v-model.number="n" min="0" max="256"><b class="num">{{n}}</b></label>
      <label class="line">观察线程 <input type="range" v-model.number="lane" min="0" :max="t-1"><b class="num">{{owner}}</b></label>
      <div class="rack" v-for="r in 8" :key="r" :class="{start:(r-1)*32%t===0}" aria-hidden="true">
        <span>{{(r-1)*32}}</span>
        <i v-for="a in 32" :key="a" :class="{used:(r-1)*32+a<=n,mine:(r-1)*32+a<=n&&((r-1)*32+a-1)%t===owner}"></i>
      </div>
      <div class="answer" aria-live="polite">线程 {{owner}} {{ held.length ? '读取第 '+held.join('、')+' 列' :'没有有效输入，部分和为 0' }}。全块有 {{Math.min(t,n)}} 个线程读到数据。</div>
    </div>
    <figcaption>每排连续 32 列，横线分隔块内的各轮读取。浅色为有效输入，深色归当前线程。把长度从 97 减到 96，观察哪一次读取消失。</figcaption>
  </figure>
</template>
<style scoped>
.rack{display:grid;grid-template-columns:28px repeat(32,minmax(0,1fr));align-items:center;gap:2px;margin:2px 0}
.rack.start{border-top:1px solid var(--edge);padding-top:4px;margin-top:4px}
.rack span{font-size:12px;color:var(--hint)}
.rack i{height:16px;border:1px solid var(--edge);border-radius:2px}
.rack i.used{background:var(--tile);border-color:transparent}
.rack i.mine{background:var(--ac);outline:1px solid var(--ac)}
</style>
