<script setup>
import { ref, computed } from 'vue'
import '../recovery/trace.css'
import log from '../../../../../examples/inference-systems/results/speculation/prefix.json'
const method=ref('base0')
const active=ref([false,false,false])
const code=computed(()=>active.value.map(Number).join(''))
const result=computed(()=>log.rows[method.value][code.value])
const sum=xs=>xs.reduce((x,y)=>x+y,0)
const pair=computed(()=>[18493,65101].map(id=>result.value.scores.find(([i])=>i===id)[1]))
</script>

<template>
  <figure class="restore-fig">
    <div class="opts">
      <button :aria-pressed="method==='base0'" @click="method='base0'">逐词基线</button>
      <button :aria-pressed="method==='model3'" @click="method='model3'">三项草稿</button>
    </div>
    <strong>选中的阶段与另三条请求混批</strong>
    <div class="opts">
      <button v-for="(t,i) in ['预填充','历史追加','当前调用']" :key="i" :aria-pressed="active[i]" @click="active[i]=!active[i]">{{t}}</button>
    </div>
    <div class="cells">
      <span v-for="(word,i) in ['在','像']" :key="i" :class="result.text===word?'teal':'blue'">{{word}} · {{[18493,65101][i]}}<br>{{pair[i].toFixed(3)}}</span>
    </div>
    <div class="note" aria-live="polite">{{log.prefix_text}}<b>{{result.text}}</b>。{{pair[0]===pair[1]?'同分时取较小编号。':''}}<br>全词表 TV {{result.tv.toFixed(5)}}，{{result.diff_count}} 列分数不同。</div>
    <div>预填充 KV 相异 {{sum(result.prefill_kv_differences)}} 项，后续追加相异 {{sum(result.added_kv_differences)}} 项。</div>
    <figcaption>记录 {{code}}，1 表示混批，0 表示单独执行。比较对象始终是同一策略的 000。每次改变一个开关，观察前两个分数何时交换次序。</figcaption>
  </figure>
</template>
