<script setup>
import '../gpu/panels.css'
import {ref,computed} from 'vue'
const cut=ref(5), width=ref(2)
const used=computed(()=>Math.min(cut.value,12-cut.value,width.value))
</script>
<template>
<figure class="ker rank">
 <div class="panel">
  <div class="top">12 行因果混合矩阵<span class="label">向右是写入位置，向下是读出位置</span></div>
  <div class="options"><button v-for="n of [1,2,4,8]" :key="n" :aria-pressed="width===n" @click="width=n">N = {{n}}</button></div>
  <label class="line">在第 {{cut}} 行后切开<input type="range" min="1" max="11" v-model.number="cut"></label>
  <div class="pair">
    <div class="grid" aria-hidden="true"><template v-for="i in 12" :key="i"><i v-for="j in 12" :key="j" :class="{yes:i>=j,future:i>cut&&j<=cut,sep:i===cut,col:j===cut}"></i></template></div>
    <div>
    <div>左下跨界矩形</div>
    <b>{{12-cut}} × {{cut}}</b>
    <div class="note">左因子 {{12-cut}} × {{width}}<br>右因子 {{width}} × {{cut}}</div>
    <b class="num">秩 ≤ {{used}}</b>
    </div>
  </div>
  <div class="answer" aria-live="polite">每通道可用 {{width}} 个数传递旧写入。{{width<Math.min(12-cut,cut)?'此处状态宽度给出了更紧的秩界。':'此处矩形的短边已经不超过状态宽度。'}}</div>
 </div>
 <figcaption>着色区域连接切口两侧的位置。改变 N 只改变分解的中间维，不改变哪些时间配对可见。图中给出上界，实际秩还取决于参数。</figcaption>
</figure>
</template>
<style scoped>
.pair{display:flex;justify-content:center;gap:6%;align-items:center;font-size:13px}
.grid{width:52%;max-width:230px;display:grid;grid-template-columns:repeat(12,1fr);gap:2px}
.grid i{aspect-ratio:1;background:var(--vp-c-bg-soft);box-sizing:border-box}
.grid .yes{background:var(--vp-c-divider)}.grid .future{background:var(--ac)}
.grid .sep{border-bottom:2px solid var(--text)}.grid .col{border-right:2px solid var(--text)}
</style>
