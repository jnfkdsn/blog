<script setup>
import {computed,ref} from 'vue'
const replay=ref(32), corrected=ref(false)
const trim=computed(()=>replay.value*1920-(corrected.value?555:0))
const start=computed(()=>(32-replay.value)*1920+trim.value)
</script>
<template>
  <figure class="join">
    <strong>第二块从哪里开始播放</strong>
    <div class="options">
      <button v-for="n in [32,25]" :key="n" :aria-pressed="replay===n" @click="replay=n">带回 {{n}} 帧历史</button>
    </div>
    <div class="options">
      <button v-for="(s,i) in ['按倍率裁剪','按实际长度裁剪']" :key="s" :aria-pressed="corrected===(i===1)" @click="corrected=i===1">{{s}}</button>
    </div>
    <div class="calc" aria-live="polite">
      <div>第二次解码从整段的第 {{(32-replay)*1920}} 点算起。</div>
      <div>先裁掉 {{trim}} 点，保留的第一点是 <b>{{start}}</b>。</div>
    </div>
    <div class="track" :class="{fixed:corrected}" aria-hidden="true">
      <span>第一块</span><span>{{corrected?'已接回':'少 555 点'}}</span><span>第二块</span>
    </div>
    <div class="range">0 &nbsp;…&nbsp; 60884　·　60885 … 61439　·　61440 … 76244</div>
    <div class="verdict">{{corrected?(replay===32?'长度相符。用全部历史重算，最大绝对差约为 0.00000024。':'长度相符。缺少前 7 帧历史，实测最大绝对差约为 0.1214。'):'拼接后有 75,690 个点。第一块交付到 60,884，下一点应当是 60,885。'}}</div>
    <figcaption>图中放大了接缝。横坐标是整段输出中的采样点编号，从 0 起算。误差来自固定输入的 CPU 实验。</figcaption>
  </figure>
</template>
<style scoped>
.join{margin:1.4rem 0;padding:clamp(10px,2vw,20px);border:1px solid var(--vp-c-divider);border-radius:12px;font-size:.9rem;line-height:1.7}
.options,.track{display:flex;gap:.4rem;margin-top:.55rem;flex-wrap:wrap}
.options button{flex:1 1 118px;padding:5px 2px;border-radius:6px;color:var(--vp-c-text-1);background:var(--vp-c-bg-soft);border:1px solid var(--vp-c-divider)}
.options button[aria-pressed=true]{background:#126a68;color:white}
.options button:focus-visible{outline:2px solid var(--vp-c-brand-1);outline-offset:2px}
.calc,.verdict{margin:.85rem 0;font-variant-numeric:tabular-nums}
.track{gap:1px;border-radius:7px;overflow:hidden;text-align:center;font-size:.85rem;color:white}
.track span{background:#30688e;flex:1;padding:8px 0}
.track span+span{background:#995116;flex:1.5}
.track span:last-child,.fixed span+span{background:#126a68}
.track span:last-child{flex:1}
.range{font:clamp(11px,2.1vw,13px)/1.6 var(--vp-font-family-mono);text-align:center;margin-top:.4rem}
.join figcaption{font-size:.84rem;color:var(--vp-c-text-2)}
</style>
