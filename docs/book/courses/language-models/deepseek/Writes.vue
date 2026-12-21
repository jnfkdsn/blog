<script setup>
import {ref,computed} from 'vue'
const t=ref(1025)
const paired=computed(()=>Math.floor(t.value/2))
</script>
<template>
  <figure class="ced-figure">
    <div class="switches">
      <button v-for="(name,k) in ['原前缀','追加「雨」','再加「了」']" :key="name" type="button" :aria-pressed="t===1024+k" @click="t=1024+k">{{name}}</button>
    </div>
    <div aria-live="polite">
      <div class="summary"><b>{{t}} 个位置</b><b>{{t+3*paired}} 条全局主 KV</b></div>
      <div class="header row"><span>写入层</span><span>1022</span><span>1023</span><span>1024</span><span>1025</span></div>
      <div v-for="i in [2,8,14]" :key="i" class="row">
        <b>{{i}}</b><span class="old wide">组 511</span>
        <template v-if="t<1026"><span :class="{half:t===1025}">{{t===1025?'待合并':'—'}}</span><span>—</span></template>
        <span v-else class="ready wide">组 512</span>
      </div>
      <div class="row"><b>20</b><span v-for="p in [1022,1023,1024,1025]" :key="p" :class="{old:p<1024,ready:p>=1024&&p<t}">{{p<t?p:'—'}}</span></div>
      <div class="strip">{{t===1025?'三层暂存向量与门分数，只有第 20 层增加一项。':t===1026?'三个半组同时完成，连同第 20 层共新增四项。':'所有旧组已经完成，每个编码器写入层有 512 项。'}}</div>
    </div>
    <figcaption>上方是输入位置，下方是各层的全局记录编号。橙色表示已有输入但还不能读取的半组。局部窗口每步都更新，未画出。</figcaption>
  </figure>
</template>
<style src="./trace.css"></style>
<style scoped>
.summary {display:flex;justify-content:space-between;flex-wrap:wrap;gap:5px}
.row {display:grid;grid-template-columns:1.25fr repeat(4,1fr);gap:4px;text-align:center;margin:5px 0}
.row span,.row b {display:grid;align-items:center;min-height:36px;border-radius:5px}
.header {color:var(--muted);font-size:.8rem}
.wide {grid-column:span 2}
.old {background:var(--indigo);color:white}
.ready {background:var(--ink);color:white}
.half {background:var(--gold);color:white}
.strip {margin-top:12px}
@media(max-width:410px){.row{gap:3px;font-size:.74rem}}
</style>
