<script setup>
import { ref, computed } from 'vue'
import text from '../../../../../examples/inference-systems/results/state/retrieval.txt?raw'
const samples = text.trim().split('\n').slice(1).map(t=>JSON.parse(t))
const names = {full:'完整历史',two:'两位量化',four:'四位量化',select:'按查询选页',tail:'仅留近期'}
const input = ['提示末行','Paragraph','空格','1','2','句点']
const index = ref(24)
const method = ref('two')
const sample = computed(()=>samples.find(r=>r.index===index.value))
const outputs = computed(()=>Object.fromEntries(sample.value.results.map(x=>[x.method,x])))
const current = computed(()=>outputs.value[method.value])
const fmt = x=>x===0 ? '0' : x < .0001 ? x.toExponential(1) : x.toFixed(4)
</script>
<template>
  <figure class="questions">
    <figcaption>同一道段落检索题的两次生成</figcaption>
    <div class="settings">
      <label>样本 <select v-model.number="index">
        <option v-for="s in samples" :key="s.index" :value="s.index">{{ s.index }} · {{ s.length }} 项输入</option>
      </select></label>
      <label>读取方法 <select v-model="method">
        <option v-for="k in ['two','four','select','tail']" :key="k" :value="k">{{names[k]}}</option>
      </select></label>
    </div>
    <div aria-live="polite">
      <div>参考段号　{{ current.targets.join('、') }}</div>
      <div class="cards">
        <div v-for="key in ['full', method]" :key="key">
          <b>{{ names[key] }}</b>
          <div>提取到 {{ outputs[key].numbers.join('、') || '零个数字' }}</div>
          <div>得分 {{ +outputs[key].score.toFixed(3) }}</div>
          <small>生成 {{ outputs[key].generated }} 项，{{ outputs[key].stopped ? '遇到终止符' : '达到上限' }}</small>
        </div>
      </div>
      <p>{{ current.first_difference ? '自由生成从第 ' + current.first_difference + ' 个输出编号开始不同。' : '自由生成的编号序列相同。' }}</p>
      <b>强制输入相同内容时，下一项的词表 TV</b>
      <div v-for="(val,i) in current.tv" :key="i" class="step"><span>{{ input[i] }}</span>
        <span class="meter" aria-hidden="true"><i :style="{width:val*100+'%'}"/></span>
        <span>{{ fmt(val) }}</span>
      </div>
    </div>
    <small>条形长度按 0 到 1 线性显示。每行接在上一行之后。固定的五个输入只用于比较分布，不参与上面两份回答的评分。</small>
  </figure>
</template>
<style scoped>
.questions{margin:1.5rem 0;border:1px solid var(--vp-c-divider);border-radius:12px;background:var(--vp-c-bg-soft);padding:16px;line-height:1.7;font-size:.9rem;font-variant-numeric:tabular-nums}
figcaption{font-weight:650}
.settings{display:flex;flex-wrap:wrap;gap:6px 16px;margin:.7rem 0}
label{display:flex;gap:7px;align-items:center}
select{font:inherit;appearance:auto;color:inherit;padding:4px 5px;border-radius:6px;border:1px solid var(--vp-c-divider);background:var(--vp-c-bg)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(175px,100%),1fr));gap:8px;margin-top:6px}
.cards>div{background:var(--vp-c-bg);padding:9px 12px;border-left:3px solid #298d7d;border-radius:5px}
.cards>div+div{border-color:#9c83db}
.questions p{margin:9px 0}
.step{display:grid;grid-template-columns:5.5em 1fr 4.6em;align-items:center;gap:5px}
.step span:last-child{text-align:right}
.meter{height:8px;border-radius:4px;overflow:hidden;background:var(--vp-c-divider)}
.meter i{display:block;background:#9c83db;height:100%}
small{display:block;font-size:.82rem;color:var(--vp-c-text-2)}
.questions>small{margin-top:8px}
</style>
