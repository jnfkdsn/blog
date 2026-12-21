<script setup>
import {ref} from 'vue'
const advanced = ref(true)
</script>

<template>
  <figure class="recover">
    <div class="options">
      <button v-for="mode in [false,true]" :key="String(mode)" type="button"
        :aria-pressed="mode === advanced" @click="advanced=mode">
        {{ mode ? '辅助块已读「了」' : '只提出候选「了」' }}
      </button>
    </div>
    <div class="grid" aria-live="polite">
      <b>输入</b><b>已确认的前缀</b><b>拒绝后丢弃</b><b>下次补算</b>
      <strong>主干</strong><span>始　下　雨</span><s>了</s><em>天</em>
      <strong>辅助</strong><span>始 ＋ 下<br>下 ＋ 雨</span>
      <s v-if="advanced">雨 ＋ 了</s><small v-else>无</small><em>雨 ＋ 天</em>
    </div>
    <figcaption>辅助行的「下 ＋ 雨」表示把「下」处的主干表示与「雨」的嵌入配对。它预测了被拒绝的字，输入却仍然有效。表中按依赖分组，主干和辅助块无需同时执行。</figcaption>
  </figure>
</template>

<style scoped>
.recover{margin:1.5rem 0;border:1px solid var(--vp-c-divider);border-radius:12px;padding:14px;background:var(--vp-c-bg-soft)}
.options{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
button{padding:5px 10px;border:1px solid var(--vp-c-divider);font-size:.86rem;border-radius:8px;color:var(--vp-c-text-2)}
button[aria-pressed=true]{color:var(--vp-c-brand-1);border-color:currentColor;background:var(--vp-c-bg)}
.grid{display:grid;grid-template-columns:.65fr 1.45fr 1.2fr 1fr;gap:4px;align-items:stretch;text-align:center;font-size:.9rem;line-height:1.6}
.grid>*{display:grid;place-items:center;padding:6px 2px;font-style:normal;border-radius:6px}
b,small{font-size:.84em;color:var(--vp-c-text-2)}
span,small{background:var(--vp-c-bg)}
s{background:var(--vp-c-danger-soft);color:var(--vp-c-danger-1)}
em{background:var(--vp-c-brand-soft);color:var(--vp-c-brand-1)}
figcaption{margin-top:12px;color:var(--vp-c-text-2);font-size:.88rem;line-height:1.7}
@media(max-width:480px){.recover{padding:8px}.grid{font-size:.78rem;gap:2px}.options button{font-size:.76rem;flex:1;padding:4px}}
</style>
