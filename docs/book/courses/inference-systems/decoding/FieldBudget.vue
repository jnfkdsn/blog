<script setup>
import {ref, computed} from 'vue'
import '../recovery/trace.css'
import data from '../../../../../examples/inference-systems/results/decoding/model.json'
const limit=ref(13)
const forced=ref(false)
const trial=computed(()=>forced.value?data.field.forced:data.field.trials.find(t=>t.limit===limit.value))
function choose(v){limit.value=v;forced.value=false}
const atValue=computed(()=>trial.value.trace.find(([q])=>q===8))
</script>
<template>
<figure class="restore-fig">
  <strong>同一个输入，改变最大生成长度</strong>
  <div class="opts">预算<button v-for="t in data.field.trials" :key="t.limit" @click="choose(t.limit)" :aria-pressed="limit===t.limit">{{t.limit}}</button></div>
  <div class="opts" v-if="limit===13"><button :aria-pressed="!forced" @click="forced=false">自由选择</button><button :aria-pressed="forced" @click="forced=true">指定短拼法</button></div>
  <div aria-live="polite" v-if="atValue">
    到达句子开头用过的编号
    <div class="cells"><span class="blue" v-for="id in trial.history.slice(0,limit-atValue[1])" :key="id">{{id}}</span></div>
    <div class="tokens">
      <span v-for="i in 10" :key="i" :class="i<=atValue[1]?'teal':'gold'">{{i}}</span>
    </div>
    <div>写完指定内容并结束至少需要 10 步，当前还剩 {{atValue[1]}} 步。</div>
    <div class="note">“他说” {{atValue[2].includes(104318)?'可选':'被排除'}}，模型选中 {{atValue[3]}}。<br>实际使用 {{trial.history.length}} 步，含 EOS。<div class="output">{{trial.text}}</div></div>
  </div>
  <div v-else class="note" aria-live="polite">起点无可行编号。即使最短的答案也需要 10 步。</div>
  <figcaption>色块表示余下步骤能否覆盖目标句子的最短后缀。13 和 14 步都用自由选择时，两次到达句子开头的编号完全相同。</figcaption>
</figure>
</template>
<style scoped>
.tokens {display:grid;grid-template-columns:repeat(10,1fr);gap:2px;text-align:center;margin:.8rem 0 .25rem}
.tokens span {padding:.45rem 0;border-radius:.2rem}
.output {overflow-wrap:anywhere;margin-top:.5em;font-family:var(--vp-font-family-mono)}
</style>
