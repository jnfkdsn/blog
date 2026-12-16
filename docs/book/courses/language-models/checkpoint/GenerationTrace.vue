<script setup>
import {ref,computed} from 'vue'
const mode=ref(0),step=ref(2)
const words=['法国','的','首','都是','____','换行','A','.']
const ids=[104328,9370,59975,100132,2130,198,32,13]
const cap=computed(()=>mode.value?2:4)
const i=computed(()=>Math.min(cap.value,step.value))
const n=computed(()=>3+i.value)
</script>
<template>
<figure class="lm-fig generation-trace">
  <div class="choices">
    <button v-for="(m,j) in ['最多四项','遇换行也停']" :key="j" :aria-pressed="mode===j" @click="mode=j">{{m}}</button>
  </div>
  <div class="choices">调用
    <button v-for="j in cap" :key="j" :aria-pressed="i===j" @click="step=j">{{j}}</button>
  </div>
  <div class="band" aria-live="polite">
    <div class="tokens">
      <div v-for="(t,j) in words.slice(0,n+1)" :key="j" :class="{latest:j===n}">
        <b>{{t}}</b><small>{{ids[j]}}</small><span>{{j===n?'刚选出':'KV '+j}}</span>
      </div>
    </div>
    <div class="answer">本轮输入 {{i===1?'提示四项':words[n-1]}}，缓存已有 {{n}} 格。</div>
    <div>{{i===cap?(mode?'换行满足停止条件。':'四项预算用完。'):'下一轮只送入刚选出的编号。'}}</div>
  </div>
  <figcaption>每一帧停在选出一个编号之后。蓝格已写入缓存，虚线格只写进了返回序列。换行指编号 198。</figcaption>
</figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.tokens{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;margin-bottom:10px}
.tokens div{display:grid;justify-items:center;border-radius:6px;padding:5px 0;background:var(--wash);color:var(--blue)}
.tokens span,.tokens small{font-size:clamp(11px,3vw,13px)}
.tokens .latest{background:var(--faint);color:var(--teal);outline:1px dashed currentColor;outline-offset:-1px}
@media(min-width:750px){.tokens{grid-template-columns:repeat(8,minmax(0,1fr))}}
</style>
