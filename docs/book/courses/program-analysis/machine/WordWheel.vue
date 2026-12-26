<script setup lang="ts">
import { ref, computed } from 'vue'
import StudyFigure from '../StudyFigure.vue'
const limit=ref(253)
const step=ref(64)
const model=ref(2)
const done=computed(()=>limit.value===252 ? 63:64)
const frames=computed(()=>{
 const p=Math.min(step.value,done.value), stopped=p===done.value
 const i=p===64 ? [256,252,0][model.value] : p*4
 const why=!stopped?'守卫为真，下一步尝试加 4。':p===63?'守卫为假，在 252 退出。':
 ['守卫为假，在 256 退出。','从 252 加 4 会溢出，未产生新的循环头。','再次到达 0，与初态相同，随后重复。'][model.value]
 return {i,p,why,failed:p===64 && model.value===1}
})
</script>
<template>
 <StudyFigure label="64 次加法附近的循环头">
  <div class="controls"><button v-for="v in [252,253]" :key="v" :aria-pressed="limit===v" @click="limit=v;step=64">i &lt; {{v}}</button></div>
  <div class="controls"><button v-for="(name,i) in ['数学整数','8 位检查','8 位回绕']" :key="name" :aria-pressed="model===i" @click="model=i">{{name}}</button></div>
  <div class="sheet">
    <div class="label">尝试加法 {{frames.p}} 次</div>
    <input aria-label="已尝试次数" type="range" min="0" :max="done" :value="frames.p" @input="step=Number(($event.target as HTMLInputElement).value)">
    <div class="track"><span v-for="k in [0,1,2,61,62,63]" :key="k" :class="{active:k*4===frames.i}">{{4*k}}</span></div>
    <div class="hint">上排只列出首尾各三个能用 8 位表示的循环头。</div>
    <div class="state" aria-live="polite"><strong class="value">{{frames.failed?'最后的 i':'i'}} = {{frames.i}}</strong>　{{frames.why}}</div>
  </div>
  <div class="controls"><button @click="step=0">初态</button><button @click="step=62">到 248</button><button :disabled="step>=done" @click="step++">再加一次</button></div>
 </StudyFigure>
</template>
<style scoped>
input{width:100%;accent-color:var(--ink);margin:10px 0}
.track{display:flex;gap:3px;text-align:center}
.track>span{border:1px solid var(--line);border-radius:6px;flex:1}
.track>span:nth-child(4){margin-left:7%}
.state{margin:12px 0 4px}
</style>
