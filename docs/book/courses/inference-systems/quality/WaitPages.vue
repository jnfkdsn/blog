<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
const t=ref(8),keep=ref(true),same=ref(true)
const n=computed(()=>keep.value&&same.value?8:0)
const end=computed(()=>t.value+16-n.value)
const cost=computed(()=>keep.value?3*t.value+3:9)
</script>

<template>
  <figure class="restore-fig">
    <strong>保留预订分支 A，还是只留下查询分支 B</strong>
    <div class="opts"><button @click="keep=true" :aria-pressed="keep">保留 A</button><button @click="keep=false" :aria-pressed="!keep">释放 A</button></div>
    <label>工具在时刻 {{t}} 返回<input type="range" min="4" max="16" step="1" v-model.number="t"></label>
    <div class="view">
      <div>0 到 3</div><div class="cells"><span class="blue">共 1</span><span class="blue">共 2</span><span :class="keep?'teal':''">{{keep?'A':'空'}}</span><span class="gold">B</span></div>
      <div>3 到 {{t}}</div><div class="cells"><span v-for="i in 3" :key="i" :class="keep?'teal':''">{{keep?'A':'空'}}</span><span>空</span></div>
    </div>
    <div>等待期间合计 {{cost}} 页时间单位。</div>
    <div class="opts"><button :aria-pressed="!same" @click="same=!same">切换共享域</button></div>
    <div>交付时刻 {{end}}，{{end<=20?'按时':'超时'}}。虚线是截止时刻 20。</div>
    <div class="track"><span class="gold" :style="{width:t/32*100+'%'}"></span><span class="blue" :style="{width:(15-n)/32*100+'%'}"></span><span class="teal" style="width:3.125%"></span></div>
    <div class="note" aria-live="polite">{{same?'共享域保持':'共享域已变'}}，复用 {{n}} 项。<br>等待 {{t}} ＋ 恢复 {{15-n}} ＋ 交付 1</div>
    <figcaption>共 1、共 2 是原先的两张公共页。释放 A 后，B 仍用到时刻 3。时间条按等待、恢复与交付分段，采用假设时钟。</figcaption>
  </figure>
</template>

<style scoped>
.view{display:grid;grid-template-columns:max-content 1fr;gap:.46rem;align-items:center}
.view .cells{margin:0;font-size:.8rem}
.track{display:flex;height:1.6rem;position:relative;background:var(--vp-c-bg);border-radius:.25rem;margin-top:.6rem}
.track:after{position:absolute;left:62.5%;top:-.2rem;bottom:-.2rem;content:"";border-left:2px dashed var(--vp-c-text-1)}
.track span{border-bottom:3px solid currentColor}
</style>
