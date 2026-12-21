<script setup>
import {ref,computed} from 'vue'
import './figures.css'
const entry = ref(1)
const known = computed(()=>entry.value!==null)
const pair = (x,y) => known.value ? '(' + x + ', ' + y + ')' : '等待入口'
const e = computed(()=>[1.5-.25*entry.value, 2.125-.0625*entry.value])
const g = computed(()=>.5*entry.value+e.value[0])
const out = computed(()=>.5*g.value+e.value[1])
</script>
<template>
  <figure class="rec-figure plan">
    <strong>同一块的局部预计算与入口依赖</strong>
    <div class="controls">
      <button v-for="v in [null,0,1]" :key="String(v)" :aria-pressed="entry===v" @click="entry=v">
        {{v===null?'尚未收到入口':'入口为 '+v}}
      </button>
    </div>
    <div class="twins">
      <div><b>SSD</b><br>内容 X<br>读写向量 B、C</div>
      <div><b>Gated DeltaNet</b><br>键 K、值 V<br>查询 Q</div>
    </div>
    <div class="stage">↓　只依赖块内输入和系数　↓</div>
    <div class="twins">
      <div class="tile">形成局部矩阵<br>与出口写入<br><b>Y<sub>local</sub> = (1.5, 3.25)</b><br>R = 3.25</div>
      <div class="tile">构造 H，三角求解<br>两组右端<br><b>U = (1.5, 2.125)</b><br>W = (1/4, 1/16)</div>
    </div>
    <div class="stage" :class="{pending:!known}">上一块的出口　→　{{known?entry:'？'}}</div>
    <div class="twins results" :class="{pending:!known}">
      <div class="tile">↓　补入口读出<br>各行增加<br><b>{{pair(0.5*entry,0.25*entry)}}</b></div>
      <div class="tile">↓　修正写入残差<br>E = U − WS₀<br><b>{{pair(...e)}}</b></div>
      <div class="tile on">↓　相加得到 Y<br>{{pair(1.5+.5*entry,3.25+.25*entry)}}<br>出口 {{known?3.25+.25*entry:'待定'}}</div>
      <div class="tile on">↓　读出并更新<br>{{pair(g,out)}}<br>出口 {{known?out:'待定'}}</div>
    </div>
    <div class="summary" aria-live="polite">{{!known?'两边都能提前算出一部分量。右边的 U 还要经过读出才能成为输出。':entry===0?'零入口使 E 等于 U，第二行仍要读到第一行留下的写入。':'右侧第一步的写入量从 1.5 降为 1.25。入口既影响直接读出，也改变块内实际写入。'}}</div>
    <figcaption>两步标量对照。两边的输入都是 (3, 5)，保留率都是 0.5。SSD 写向量取 0.5，读向量取 1。右侧键与查询都为 1，写入步长取 0.5。两边恰好都按单位系数读取标量状态。</figcaption>
  </figure>
</template>
<style scoped>
.twins{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.45rem;text-align:center;align-items:stretch}
.plan .tile{padding:.55rem .18rem;font-size:.87rem;overflow-wrap:anywhere}
.plan .tile:not(.on){color:var(--vp-c-text-1)}
.stage{color:var(--vp-c-brand-1);font-weight:600;text-align:center;margin:.55rem 0;border-block:1px dashed var(--vp-c-divider);padding:.3rem 0}
.plan .pending .tile,.plan .stage.pending{color:var(--vp-c-text-2);background:transparent;border-color:var(--vp-c-divider)}
@media(max-width:520px){.twins,.plan .tile{font-size:.8rem;line-height:1.65}.twins{gap:.3rem}}
</style>
