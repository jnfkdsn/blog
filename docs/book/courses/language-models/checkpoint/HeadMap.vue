<script setup>
import {ref,computed} from 'vue'
const h=ref(4),g=ref(2),pick=ref(1)
const r=computed(()=>h.value/g.value)
const group=i=>Math.floor(i/r.value)
const options=computed(()=>h.value===4?[4,2,1]:[14,7,2,1])
</script>
<template>
<figure class="lm-fig head-map">
  <div class="choices">查询头数
    <button v-for="n in [4,14]" :key="n" :aria-pressed="h===n" @click="h=n;g=2;pick=n/2-1">{{n}}</button>
  </div>
  <div class="choices">键值头数
    <button v-for="n in options" :key="n" :aria-pressed="g===n" @click="g=n">{{n}}</button>
  </div>
  <div class="band">
    <div class="headrow" :style="{'--count':h===4?4:7}">
      <button v-for="n in h" :key="n" :aria-pressed="pick===n-1" :class="{peer:group(n-1)===group(pick)}" @click="pick=n-1">
        <span>Q{{n-1}}</span><b>↓</b><span>{{group(n-1)}}</span>
      </button>
    </div>
    <div class="answer" aria-live="polite">Q{{pick}} 读第 {{group(pick)}} 组。每组有 {{r}} 个查询头。</div>
    <div class="rail"><i v-for="n in g" :key="n" :class="{on:n-1===group(pick)}"></i></div>
    <div>每个位置写入 {{g}} 个键、{{g}} 个值</div>
  </div>
  <figcaption>点选任一查询头，上排 Q 下方是它读取的组号。高亮的查询共用下方同一格 KV。把查询头数换成 14，比较 Q6 和 Q7。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.headrow{display:grid;grid-template-columns:repeat(var(--count),minmax(0,1fr));gap:3px}
.headrow button{display:grid;justify-items:center;padding:6px 0;line-height:1.4;font-size:clamp(11px,2.95vw,15px)}
.headrow .peer{background:var(--wash);color:var(--blue)}
.headrow button[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--blue);border-color:var(--blue)}
.rail{display:flex;gap:3px;margin:8px 0}
.rail i{background:var(--edge);flex:1;height:16px;border-radius:4px}
.rail .on{background:var(--blue)}
</style>
