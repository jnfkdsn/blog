<script setup>
import {ref,computed} from 'vue'
const step=ref(1)
const swap=ref(1)
const results=[['0','0'],['0','0.19550'],['0','0.01066']]
const selected=computed(()=>step.value?[0,2,4]:[0,2,3])
</script>
<template>
  <figure class="ced-figure">
    <div class="cap">第 14 层 · 共同前缀「始下雨了下雪了大」</div>
    <div class="fork"><div>分支 A　雨</div><div>分支 B　雪</div></div>
    <div class="cap">继续 B，选择位置 8 留下的状态</div>
    <div class="switches">
      <button v-for="(name,k) in ['保留原值','换入 A 半组','只换门分数']" :key="name" type="button" :aria-pressed="swap===k" @click="swap=k">{{name}}</button>
    </div>
    <div class="switches">
      <button v-for="(name,k) in ['第 1 步　输入天','第 2 步　输入了']" :key="name" type="button" :aria-pressed="step===k" @click="step=k">{{name}}</button>
    </div>
    <div aria-live="polite">
      <div class="items">
        <span v-for="j in [0,1,2,3,4]" :key="j" :class="{pick:selected.includes(j),wrong:swap!==0&&j===4}">
          组 {{j}}<b>{{j===4&&swap?'已改变':'原内容'}}</b>
          <span>{{selected.includes(j)?'↓ 读取':'跳过'}}</span>
        </span>
      </div>
      <div class="strip">
        <b>与原分支比较　TV = {{results[swap][step]}}</b>
        <div>{{!swap?'快照完整，两个位置均与从头计算一致。':step?'第 4 组被选中，错误的内容进入注意力。':'第 4 组已经写错，但本次没有选中它。'}}</div>
      </div>
    </div>
    <figcaption>同样的下一项分别送入正确快照和待检查的快照。图中列出两条路径共同选中的组号，数值来自窄模型的实际输出。</figcaption>
  </figure>
</template>
<style src="./trace.css"></style>
<style scoped>
.fork {display:flex;text-align:center;gap:5px;margin:8px 0}
.fork div {flex:1;padding:7px;background:var(--tone);border-radius:7px;border-top:3px solid var(--gold)}
.fork div+div {border-color:var(--ink)}
.switches {margin-top:6px}
.items {display:grid;grid-template-columns:repeat(5,1fr);gap:5px;padding:3px 0 12px}
.items span {text-align:center;border-radius:6px;padding:7px 0}
.items b {display:block;font-size:.87em;font-weight:600;margin:3px 0}
.items>span {background:var(--tone)}
.items .pick {background:var(--indigo);color:white}
.items .wrong {background:var(--gold);color:white}
@media(max-width:400px){.items{gap:2px;font-size:.76rem}.switches button{padding:5px 2px}}
</style>
