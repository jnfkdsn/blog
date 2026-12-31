<script setup>
import {ref,computed} from 'vue'
import data from './samples.js'
import '../circuits/circuit.css'
const pitch=ref(64),cost=ref(6)
const rows=computed(()=>data.tiles.filter(x=>x.pitch===pitch.value).map(x=>({...x,time:x.plain+cost.value*x.misses})))
const scale=computed(()=>Math.max(...rows.value.map(x=>x.time)))
const best=computed(()=>Math.min(...rows.value.map(x=>x.time)))
</script>
<template>
<figure class="ckt costs">
  <div class="top">改变行距与整行填充代价</div>
  <div class="bar"><button v-for="p in [16,64,68,80]" :key="p" @click="pitch=p" :aria-pressed="pitch===p">{{p}} B</button></div>
  <div class="bar">
    <label>每行 {{cost}} 拍<input type="range" min="1" max="20" v-model.number="cost"></label>
    <button @click="cost=6">回到逐拍记录</button>
  </div>
  <div class="grid">
    <b>块高</b><b>基线 ＋ 等待</b><b>提交拍</b>
    <template v-for="r in rows" :key="r.height">
      <b>{{r.height}}</b><div>
        {{r.plain}} ＋ {{r.misses}} × {{cost}}
        <div class="strip"><i :style="{width:100*r.plain/scale+'%'}"></i><i :style="{width:100*cost*r.misses/scale+'%'}"></i></div>
      </div><strong class="tile" :class="{hot:r.time===best}">{{r.time}}</strong>
    </template>
  </div>
  <div class="answer" aria-live="polite">最短为 {{best}} 拍。<span v-if="cost===6">逐拍模型的四项原始记录为 {{rows.map(r=>r.cached).join('、')}} 拍。</span><span v-else>按原始提交基线和未命中次数重算，未重跑处理器。</span></div>
</figure>
</template>
<style scoped>
.costs .grid{grid-template-columns:3em 1fr 4em;align-items:center;gap:12px 5px;font-size:13px}
.strip{display:flex;height:9px;border-radius:3px;overflow:hidden;margin-top:4px}.strip i{background:var(--sel)}.strip i+i{background:#c88944}
</style>
