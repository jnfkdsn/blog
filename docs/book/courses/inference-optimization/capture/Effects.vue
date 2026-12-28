<script setup>
import {computed,ref} from 'vue'
import data from '../../../../../examples/inference-optimization/results/capture/effects.json'
import './panels.css'
const op = ref('wrong')
const prune = ref(false)
const result = computed(() => {
  const e = data.data[op.value]
  return prune.value ? e.pruned : e
})
const kept = computed(() => result.value.fx[0].names.includes(op.value+'_default'))
</script>

<template>
<figure class="runfig">
 <div class="frame">
  <div class="heading">从 FX 节点追到同一块存储上的两次读取</div>
  <div class="controls">
   <button :aria-pressed="op==='put'" @click="op='put'">声明写 pool</button>
   <button :aria-pressed="op==='wrong'" @click="op='wrong'">漏报写入</button>
  </div>
  <div class="controls">
   <button :aria-pressed="!prune" @click="prune=false">原图</button>
   <button :aria-pressed="prune" @click="prune=true">死代码消除后</button>
  </div>
  <div class="canvas">
   <div class="stepbar"><span>建立视图</span><span :class="{yes:kept}">{{op}} {{kept?'保留':'已删除'}}</span><span>读取并返回</span></div>
   <div class="pair">
    <div :class="{lit:kept}">当次读取 V[0]<br>4 → <b>{{result.current}}</b></div>
    <div :class="{lit:kept}">随后读取 V[2]<br>6 → <b>{{result.later}}</b></div>
   </div>
  </div>
  <div class="result" aria-live="polite">{{kept?'写入发生，两次读取都得到新值。':'写入没有执行，两次读取都得到原值。'}}{{op==='wrong'&&!prune?'原图还没利用错误的声明。':''}}</div>
 </div>
 <figcaption>切换算子声明与 FX 变换。四种组合都从独立的初始页池开始，读数来自 CPU 执行记录。</figcaption>
</figure>
</template>
