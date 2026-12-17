<script setup>
import { computed,ref } from 'vue'
import '../performance/panels.css'
import samples from '../../../../../examples/inference-systems/results/pressure.json'
const pages=ref(200)
const step=ref(9)
const data=computed(()=>samples[pages.value])
const point=computed(()=>data.value[step.value-1])
const blocked=computed(()=>point.value[5])
function setCap(n){pages.value=n;step.value=Math.min(step.value,data.value.length)}
function path(col,limit,base){
  return data.value.map(p=>(p[0]/41000*600).toFixed(2)+','+(base-65*p[col]/limit).toFixed(2)).join(' ')
}
const cursor=computed(()=>point.value[0]/41000*600)
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">页池
        <button v-for="n in [200,600]" :key="n" :aria-pressed="pages===n" @click="setCap(n)">{{n}} 页</button>
      </div>
      <div class="line"><span>执行时空闲页数</span><strong>{{point[1]}} / {{pages}}</strong></div>
      <svg viewBox="0 0 600 175" role="img" aria-label="上图是按容量归一化的执行期空闲页，下图是每轮重算行数，纵轴上限为 512，竖线标出所选轮次">
        <g stroke="var(--vp-c-divider)"><path d="M0 8H600 M0 73H600 M0 100H600 M0 165H600"/></g>
        <polyline :points="path(1,pages,73)" stroke="var(--vp-c-brand-1)"/>
        <polyline :points="path(2,512,165)" stroke="var(--vp-c-warning-1)"/>
        <path :d="'M'+cursor+' 0V175'" stroke="currentColor" stroke-dasharray="5 3" stroke-width="1.5"/>
        <circle :cx="cursor" :cy="73-65*point[1]/pages" r="5" fill="var(--vp-c-brand-1)"/>
        <circle :cx="cursor" :cy="165-65*point[2]/512" r="5" fill="var(--vp-c-warning-1)"/>
      </svg>
      <div class="line"><span>本轮输入 {{point[6]}} / 512 行</span><strong>重算 {{point[2]}} 行</strong></div>
      <div class="scale note"><span>0 秒</span><span>横轴为轮末时刻</span><span>41 秒</span></div>
      <label>第 {{step}} / {{data.length}} 轮
        <input type="range" min="1" :max="data.length" v-model.number="step">
      </label>
      <div class="opts">
        <button v-for="i in [9,10,11]" :key="i" :aria-pressed="step===i" @click="step=i">第 {{i}} 轮</button>
      </div>
      <output aria-live="polite">{{point[0].toFixed(2)}} ms · 未完成 {{point[3]}} 条，入批 {{point[4]}} 条</output>
      <div v-if="blocked">轮到请求 {{blocked[0]}} 时可分配 {{blocked[4]}} 页。按行预算可取 {{blocked[1]}} 行，实际取 {{blocked[2]}} 行，补足还差 {{blocked[3]}} 页。</div>
      <div v-else>本轮没有因缺页缩短输入段或跳过请求。已抢占的请求单独处理。</div>
      <div v-if="point[7].length">本轮抢占
        <span v-for="[n,count] in point[7]" :key="n"> · 请求 {{n}} 的 {{count}} 页</span>
      </div>
      <div v-else>本轮没有抢占。</div>
    </div>
    <figcaption>同一组 96 条请求，每 32 ms 计划发出一条。上图纵轴为 0 到池容量，下图为 0 到 512 行。折线连接离散轮次，空白处表示运行已经结束。</figcaption>
  </figure>
</template>
<style scoped>
.scale{display:flex;justify-content:space-between;gap:6px;font-size:12px}
svg{display:block;width:100%;overflow:visible}
polyline{fill:none;stroke-width:1.6;vector-effect:non-scaling-stroke}
</style>
