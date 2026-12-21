<script setup>
import {computed, ref} from 'vue'
const seconds = ref(2)
const frames = ref(25)
const samples = computed(() => 1920 * frames.value - 555)
const digits = n => n.toLocaleString('en-US')
</script>

<template>
  <figure class="audio-units">
    <section>
      <b>听取用户的录音</b>
      <label>输入 {{seconds}} 秒
        <input type="range" v-model.number="seconds" min="1" max="5" aria-label="录音秒数">
      </label>
      <div>波形 · 16 kHz<strong>{{digits(16000 * seconds)}} 个采样点</strong></div>
      <small>↓　每隔 160 点取一窗</small>
      <div>Mel 频谱 · 128 个频带<strong>{{100 * seconds}} 帧</strong></div>
      <small>↓　按秒分块卷积，再编码</small>
      <div>送给语言模型<strong>{{13 * seconds}} 行连续向量</strong></div>
    </section>
    <section>
      <b>合成模型的回答</b>
      <label>输出 {{frames}} 帧声码
        <input type="range" v-model.number="frames" min="1" max="40" aria-label="声码帧数">
      </label>
      <div>每帧 16 个码本<strong>{{16 * frames}} 枚离散编号</strong></div>
      <small>↓　逐帧查表，恢复时间分辨率</small>
      <div>波形 · 24 kHz<strong>{{digits(samples)}} 个采样点</strong></div>
      <small>↓　按输出采样率播放</small>
      <div>这段回答的时长<strong>约 {{(samples/24).toFixed(1)}} 毫秒</strong></div>
    </section>
    <figcaption>以 Qwen3-Omni 为例。两侧可以独立调整。输入每秒有 13 行，输出每增加一个声码帧多 80 毫秒声音。单独解码一段的起始长度还取决于第 40 章要推导的卷积裁剪。</figcaption>
  </figure>
</template>

<style scoped>
.audio-units{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:1.4rem 0;font-size:.9rem;line-height:1.65;font-variant-numeric:tabular-nums}
section{--hue:#11736b;text-align:center;padding:12px;border:1px solid var(--vp-c-divider);border-radius:12px;min-width:0;background:var(--vp-c-bg-soft)}
section+section{--hue:#455ea6}
:global(.dark .audio-units section:first-child){--hue:#64d6c0}
:global(.dark .audio-units section+section){--hue:#aec0ff}
b,label,input,small,strong{display:block}
b{color:var(--hue);font-size:1rem}label{margin:.5rem 0 .9rem}
input{accent-color:var(--hue);width:100%;margin-top:6px}
section div{border-radius:8px;background:var(--vp-c-bg);padding:.55rem 0;border-left:3px solid var(--hue)}
strong{color:var(--hue)}
small,figcaption{font-size:.85rem;color:var(--vp-c-text-2)}
small{margin:.35rem 0}
figcaption{grid-column:1/-1}
@media(max-width:545px){.audio-units{grid-template-columns:1fr;gap:8px}section{padding:8px}section div{padding:.25rem 0}label{margin:.28rem 0 .5rem}small{margin:.16rem 0}}
</style>
