<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const mode=ref(0),e=ref(2),i=ref(1)
const rows=[129,0,2,70],starts=[0,256,256,384]
const base=k=>mode.value===2?256*k:starts[k]
const size=computed(()=>mode.value===2?1024:512)
const row=computed(()=>base(e.value)+i.value)
const sf=computed(()=>mode.value===2?(2*e.value+1)*256+i.value:512+row.value)
</script>
<template>
<figure class="ker layouts">
 <div class="panel">
  <div class="top">同一行激活的两种物理位置<span class="label">专家 1 空闲</span></div>
  <div class="options"><button v-for="(n,k) of ['逐行编号','对齐终点','掩码长度']" :key="k" @click="mode=k" :aria-pressed="mode===k">{{ n }}</button></div>
  <div class="note">{{ ['512 个编号，填充标成 −1','4 个终点 [129, 256, 258, 454]','4 个长度 [129, 0, 2, 70]'][mode] }}</div>
  <div class="strip">
   <span v-for="k of [0,2,3]" :key="k" :style="{left:100*base(k)/size+'%',width:100*rows[k]/size+'%',background:k===e?'var(--ac)':'var(--vp-c-text-3)'}"></span>
   <b :style="{left:(row+.5)/size*100+'%'}"></b>
  </div>
  <div class="line label">0 <span>激活行号</span>{{ size-1 }}</div>
  <div class="options"><button v-for="k in [0,2,3]" :key="k" @click="e=k;i=1" :aria-pressed="e===k">专家 {{ k }}</button></div>
  <label class="line">组内行<input v-model.number="i" type="range" min="0" :max="rows[e]-1"><b>{{ i }}</b></label>
  <div class="metrics" aria-live="polite"><span>激活行<b>{{ row }}</b></span><span>权重行<b>{{ 384*e+128 }}</b></span><span>激活尺度偏移<b>{{ sf }}</b></span><span>权重尺度偏移<b>{{ 6*e+3 }}</b></span></div>
 </div>
 <figcaption>竖线指向选中行。固定输出列 128、归约组 1，激活尺度采用本例最紧凑的对齐步长，权重尺度沿归约组连续。偏移均以元素计。</figcaption>
</figure>
</template>
<style scoped>
.strip{margin-top:20px;height:21px}
.strip span,.strip b{display:block;position:absolute;top:0;bottom:0;min-width:2px}
.strip b{top:-5px;bottom:-5px;border-left:2px solid var(--amber)}
</style>
