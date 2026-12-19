<script setup>
import {computed,ref} from 'vue'
import '../performance/panels.css'
import panel from '../../../../../examples/inference-systems/results/online/gaps.json'
const policy=ref('fifo'), ordinal=ref('3'), selected=ref(0)
const names=['直线预测','查表预测','实测一','实测二','实测三']
const samples=computed(()=>panel[policy.value][ordinal.value])
const current=computed(()=>samples.value[selected.value])
const upper=computed(()=>Math.max(...samples.value.map(x=>x.gap)))
function pick(p,n,i){policy.value=p;ordinal.value=n;selected.value=i}
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button @click="pick('fifo','3',0)">定位五轮等待</button>
        <button @click="pick('decode','86',2)">定位单轮长耗时</button>
      </div>
      <div class="opts">
        <button v-for="(title,key) in {fifo:'按到达顺序',decode:'解码优先'}" :key="key"
          :aria-pressed="policy===key" @click="policy=key">{{title}}</button>
      </div>
      <div class="opts">请求 11
        <button v-for="n in ['3','86']" :key="n" :aria-pressed="ordinal===n"
          @click="ordinal=n">第 {{Number(n)-1}} → {{n}} 项</button>
      </div>
      <button v-for="(s,i) in samples" :key="i" class="sample" :aria-pressed="selected===i" @click="selected=i">
        <span>{{names[i]}}</span>
        <span class="axis"><span class="bar" :style="{width:100*s.gap/upper+'%'}"></span></span>
        <span>{{s.gap.toFixed(2)}} ms</span>
      </button>
      <div aria-live="polite" class="detail">
        <div class="line"><b>{{names[selected]}} · 交付轮次</b>
          <output>第 {{current.previous}} → {{current.steps.at(-1).turn}} 轮</output>
        </div>
        <div v-for="t in current.steps" :key="t.turn" class="step">
          <div class="line"><b>第 {{t.turn}} 轮</b><span>轮时 {{t.ms.toFixed(2)}} ms</span></div>
          <div v-if="t.victims.length">回收历史　请求 {{t.victims.join('、')}}</div>
          <div v-for="[who,from,count] in t.spans" :key="who" :class="{focus:who==='11'}">
            请求 {{who}}　从位置 {{from}} 算 {{count}} 行
          </div>
          <div v-if="t.stream!=null">CUDA 事件　{{t.stream.toFixed(2)}} ms</div>
        </div>
      </div>
    </div>
    <figcaption>选定策略和输出序号后，各条共用同一刻度，换条件会重新缩放。点一条展开两次交付之间的批次。起始位置等于执行前保留的历史长度。请求 11 从位置 0 重新开始时，前面的计算已经丢失。实测交付发生在轮内，交付间隔与整轮用时可以略有不同。</figcaption>
  </figure>
</template>
<style scoped>
.perf .sample{display:grid;width:100%;grid-template-columns:4.3em 1fr 6.1em;align-items:center;text-align:right;gap:6px;margin:4px 0;font-size:13px;padding:7px}
.sample>span:first-child{text-align:left}
.axis{display:block;height:9px;background:var(--vp-c-divider);border-radius:2px}
.bar{display:block;background:var(--vp-c-brand-1);height:100%;border-radius:2px}
.step{border-top:1px solid var(--vp-c-divider);padding:6px 0;font-size:13px}
.step .line{margin:0}
.step .focus{font-weight:600;color:var(--vp-c-brand-1)}
@media(max-width:380px){.perf .sample{font-size:12px;gap:3px;padding:6px 3px}}
</style>
