<script setup>
import {computed, ref} from 'vue'
import record from '../../../../../examples/language-models/transformer/results/trace.json'
const modes = {none:'原始因果遮挡', direct:'只断开 0 → 7', all:'隔离位置 0'}
const mode = ref('none'), selected = ref(7)
const data = computed(()=>record[mode.value])
const rows = computed(()=>data.value.states.map(([a,b])=>a.map((v,i)=>Math.max(...v.map((x,k)=>Math.abs(x-b[i][k]))))))
const winners = computed(()=>data.value.p.map(row=>{
  const p = Math.max(...row)
  const word = record.vocab[row.indexOf(p)]
  return word+'　'+(p*100).toFixed(3)+'%'
}))
const fmt = v=>v===0?'0':v.toFixed(4)
const change = computed(()=>Math.max(...data.value.logits[0].map((s,i)=>Math.abs(s-data.value.logits[1][i]))))
</script>
<template>
  <figure class="lm-fig model-trace">
    <div>第一条记录从「甲红」换成「甲蓝」</div>
    <div class="choices">
      <button type="button" v-for="(label,k) in modes" :key="k" :aria-pressed="mode===k" @click="mode=k">{{label}}</button>
    </div>
    <div class="grid">
      <div v-for="(label,i) in record.words[0]" :key="label+i" class="slot">
        <button type="button" :aria-pressed="i===selected" @click="selected=i" :aria-label="'位置 '+i">{{i}}</button>
        <div>{{i===0?'甲':label}}</div>
        <div v-for="(row,j) in rows" :key="j" class="delta" :class="{live:row[i]>0}" :title="fmt(row[i])">
          <span :style="{height:(100*Math.log1p(row[i])/Math.log(20))+'%'}"></span>
          <b>{{row[i]===0?'＝':'≠'}}</b>
        </div>
      </div>
    </div>
    <figcaption>三排从上到下是嵌入、第一层、第二层。柱高按 log(1 + 差值) 绘制，≠ 表示这份向量有变化。点选位置编号可读数。</figcaption>
    <div class="band" aria-live="polite">
      <div>位置 {{selected}} 的最大坐标差</div>
      <div class="detail"><div v-for="(n,l) in ['嵌入','第一层','第二层']" :key="n">{{n}}<strong>{{fmt(rows[l][selected])}}</strong></div></div>
    </div>
    <div class="answer">位置 7 的词表分数最大差 {{fmt(change)}}</div>
    <div class="winners" aria-live="polite">
      <div v-for="(word,i) in ['甲红','甲蓝']" :key="word">
        <span>首项「{{word}}」</span><strong>预测{{winners[i]}}</strong>
      </div>
    </div>
    <div class="probs">回答「红」的概率从 {{data.p[0][13].toFixed(6)}} 变为 {{data.p[1][13].toFixed(6)}}。</div>
    <figcaption>每个选项都使用同一份权重，读取两层完整重算的结果。两层采用相同的遮挡规则。</figcaption>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.winners{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin:10px 0}
.winners>div{padding:6px 1px;background:var(--panel);text-align:center;border-radius:8px;font-size:13px}
.winners strong{display:block}
.grid{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:4px}
.slot{text-align:center;line-height:1.9;font-size:13px}
.slot button{width:100%;padding:0}
.delta{position:relative;background:var(--panel);border-radius:4px;height:42px;display:grid;place-content:center;margin-bottom:5px;overflow:hidden}
.delta span{position:absolute;bottom:0;width:100%;background:var(--teal);opacity:.26}
.delta b{z-index:1;font-size:16px;color:var(--quiet)}
.live{background:var(--faint)}
.live b{color:var(--teal)}
.band{margin-top:.7em}
.detail{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;text-align:center;margin-top:.4em;color:var(--quiet);font-size:14px}
.detail strong{display:block;color:var(--ink)}
@media(max-width:385px){.grid{gap:2px}.slot{font-size:12px}.slot button{min-height:40px}}
</style>
