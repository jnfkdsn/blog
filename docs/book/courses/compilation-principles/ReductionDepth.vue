<script setup>
import {ref, computed} from 'vue'
import Panel from './StorageFigure.vue'
const tree=ref(false), units=ref(4)
const levels=computed(()=>tree.value ? [8,4,2,1,8] : [8,1,1,1,1,1,1,1,8])
const minimum=computed(()=>Math.max(Math.ceil(23/units.value),levels.value.length))
const phased=computed(()=>levels.value.reduce((v,x)=>v+Math.ceil(x/units.value),0))
</script>

<template>
  <Panel>
    <strong>一行 8 格，每项操作占一拍</strong>
    <div class="controls">
      <button v-for="isTree in [false,true]" :key="String(isTree)" :aria-pressed="tree===isTree" @click="tree=isTree">{{ isTree ? '两两合并' : '顺序比较' }}</button>
    </div>
    <div class="controls">
      执行单元
      <button v-for="p in [1,2,4,8]" :key="p" :aria-pressed="units===p" @click="units=p">{{ p }}</button>
    </div>
    <div v-for="(count,i) in levels" :key="i" class="stage">
      <span>{{ i===0 ? '加' : i===levels.length-1 ? '减' : '比' }}</span>
      <div class="dots"><i v-for="j in count" :key="j" :class="{split:j>1 && (j-1)%units===0}"></i></div>
      <span>{{ count }} 项</span>
      <span>{{ Math.ceil(count/units) }} 拍</span>
    </div>
    <div class="note" aria-live="polite">
      <div>工作量 23　最长依赖 {{levels.length}} 拍</div>
      <div>时间下界 <b>{{minimum}}</b> 拍　逐层执行 <b>{{phased}}</b> 拍</div>
    </div>
    <figcaption>每层独立排拍，竖线分隔不同拍完成的操作。最后一层依赖最终最大值和第一层的各个分数。</figcaption>
  </Panel>
</template>
<style scoped>
.stage{display:grid;grid-template-columns:1.3em 1fr 2.5em 2.5em;gap:5px;align-items:center;margin:4px 0}
.dots{display:grid;grid-template-columns:repeat(8,1fr);gap:4px}
.dots i{height:15px;background:var(--accent);border-radius:3px;position:relative}
.dots .split:before{content:"";position:absolute;height:100%;border-left:1px solid var(--vp-c-text-2);left:-3px}
</style>
