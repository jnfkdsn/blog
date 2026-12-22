<script setup>
import {computed,ref} from 'vue'
import raw from '../../../../../examples/inference-systems/results/recovery/compare.json'
import './trace.css'
import gpu from '../../../../../examples/inference-systems/results/recovery/gpu/compare.json'
const useGPU=ref(false)
const stop = ref(64)
const name = ref('tail')
const step = ref(0)
const names = {clean:'完整恢复', matrix:'清空矩阵',conv:'清空卷积',tail:'清空 KV 尾页'}
const probes = computed(()=>(useGPU.value?gpu:raw).result.checks.find(v=>v.t===stop.value && v.variant===name.value).probes)
const active = computed(()=>probes.value[step.value])
const block = ref(3)
const span = computed(()=>[Math.floor((stop.value-1)/16)*16+1, stop.value])
const focus = key => { name.value=key;block.value=key==='tail'?3:0 }
</script>
<template>
<figure class="restore-fig probe">
  <strong>Qwen3.5 恢复后，偏差从哪一层出现？</strong>
  <div class="opts" role="group" aria-label="模型与设备">
    <button :aria-pressed="!useGPU" @click="useGPU=false">0.8B · CPU</button>
    <button :aria-pressed="useGPU" @click="useGPU=true">2B · GPU</button>
  </div>
  <div class="opts" role="group" aria-label="暂停位置">
    边界
    <button v-for="i in [32,64,65]" :key="i" :aria-pressed="stop===i" @click="stop=i">{{i}}</button>
  </div>
  <div class="opts" role="group" aria-label="注入故障">
    <button v-for="(n,k) of names" :key="k" :aria-pressed="k===name" @click="focus(k)">{{n}}</button>
  </div>
  <div>{{name==='tail' ? '第 3 层清零位置 '+(span[0]===span[1]?span[1]:span.join('–'))+' 的键和值。' : name==='clean' ? '所有字段都从快照恢复。' : '只修改第 0 层，其他层完整恢复。'}}</div>
  <div class="opts" role="group" aria-label="选择后继输入">
    <button v-for="(p,i) in probes" :key="p.input_row" :aria-pressed="step===i" @click="step=i">输入 {{p.input_row}}</button>
  </div>
  <div class="bars" role="group" aria-label="按编号查看每个解码器块的最大绝对偏差">
    <button v-for="(v,k) in active.block_max" :key="k" :aria-label="'第 '+k+' 层，差 '+v" :aria-pressed="block===k" @click="block=k">
      <i :class="(k+1)%4 ? 'linear':'attn'" :style="{height: v ? (8+48*Math.log1p(v)/Math.log1p(Math.max(...active.block_max)))+'px':'0'}"></i>
      {{k}}
    </button>
  </div>
  <div>第 {{block}} 层 · {{(block+1)%4?'递推':'全注意力'}} · 最大绝对差 {{+active.block_max[block].toPrecision(5)}}</div>
  <div class="note" aria-live="polite">
    {{active.first_block===null?'全部层相同':'第一处偏差在第 '+active.first_block+' 层'}}。预测分布的总变差距离为 {{active.tv.toFixed(5)}}。<br>
    最高分编号　参照 {{active.top[0]}}，恢复后 {{active.top[1]}}。
  </div>
  <figcaption>每一列比较同一个后继输入经过相应解码器块后的向量。蓝色为递推层，黄色为全注意力层。柱高按当前图的 log(1 + 差值) 缩放，零差无柱。点编号查看数值。</figcaption>
</figure>
</template>
<style scoped>
.probe .bars {display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:3px;margin:.6rem 0}
.probe .bars button{display:flex;align-items:center;flex-direction:column;justify-content:flex-end;font-size:.82rem;height:88px;padding:3px 0;min-width:0}
.bars i{display:block;width:65%;border-radius:3px 3px 0 0}
.linear{background:var(--blue)}
.attn{background:var(--sand)}
@media(max-width: 520px){.probe .bars {grid-template-columns:repeat(6,minmax(0,1fr))}}
</style>
