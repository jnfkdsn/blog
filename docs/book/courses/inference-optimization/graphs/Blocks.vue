<script setup>
import { ref, computed } from "vue"
import "../capture/panels.css"
import pools from '../../../../../examples/inference-optimization/results/graphs/pools.json'
const kind=ref('private'), stage=ref(0)
const stages=['捕获 A','再捕获 B','删除两张图','只留小视图','释放视图','清理缓存']
const seg=computed(()=>pools.data[kind.value][['first','second','outputs','last_view','released','trimmed'][stage.value]])
const free=b=>b[0]==='inactive'
const size=b=>b[1]/1048576
const total=xs=>xs.reduce((s,b)=>s+size(b),0)
const all=computed(()=>seg.value.flat())
const active=computed(()=>total(all.value.filter(b=>!free(b))))
</script>

<template>
<figure class="runfig">
  <div class="frame">
    <div class="heading">按池标识读取的分配器快照 · MiB</div>
    <div class="controls"><button v-for="(t,k) in {private:'各自建池',shared:'共用一个池'}" :key="k" :aria-pressed="kind===k" @click="kind=k">{{t}}</button></div>
    <div class="controls"><button v-for="(s,i) in stages" :key="i" :aria-pressed="stage===i" @click="stage=i">{{s}}</button></div>
    <div aria-live="polite">
      <div class="readout"><b>段内由低地址到高地址 →</b><span class="chip">活跃分配</span></div>
      <div v-for="(blocks,i) in seg" :key="i" class="map">
        <div v-for="(b,j) in blocks" :key="j" :class="{used:!free(b)}" :style="{flex:size(b)}">{{size(b)}}<br/>{{free(b)?'空闲':'活跃'}}</div>
      </div>
      <div class="note" v-if="!seg.length">没有保留段</div>
      <div class="result">保留 {{total(all)}} · 活跃 {{active}} · 最大空闲块 {{Math.max(0,...all.filter(free).map(size))}}</div>
    </div>
  </div>
  <figcaption>每条代表一个连续段。数字取自 PyTorch 2.9.0 原生分配器，空闲指本池快照的 inactive 状态。</figcaption>
</figure>
</template>

<style scoped>
.map{display:flex;gap:2px;margin:4px 0}.map div{background:var(--box);text-align:center;padding:7px 0;border-radius:5px;font-size:13px}.map .used{background:var(--sel);color:var(--tone);font-weight:bold}
</style>
