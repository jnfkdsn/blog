<script setup>
import {ref,computed} from 'vue'
import trace from '../../../../../examples/language-models/research/results/reference.txt?raw'
import './research.css'
const layer = ref(15)
const early = computed(()=>layer.value===13)
const delta = computed(()=>trace.split('\n').find(s=>s.startsWith('hide column 0 at layer '+layer.value+' ')).trim().split(' ').slice(-3))
</script>

<template>
  <figure class="lm-study shared">
    <div class="row">
      <b>隐藏第 0 列的位置</b>
      <div class="switch"><button v-for="i in [15,13]" :key="i" @click="layer=i" :aria-pressed="layer===i">第 {{i}} 层</button></div>
    </div>
    <div class="label">沿位置 511 的计算向下读</div>
    <div class="steps">
      <div>13 层 · 写局部 KV <b>未变</b></div>
      <div :class="{hit:early}">13 层 · 注意力读出 <b>{{early?'屏蔽旧键':'正常'}}</b></div>
      <div :class="{hit:early}">14 层 · 写全局 KV <b>{{early?'可能改变':'未变'}}</b></div>
      <div class="line">最后一次写入 KV</div>
      <div class="hit">15 层 · 注意力读出 <b>{{early?'输入可能改变':'屏蔽旧键'}}</b></div>
    </div>
    <div class="readout" aria-live="polite">
      {{early?'位置 512 可以读到第 14 层改变后的 KV。':'位置 512 仍从第 13、14 层读到原来的 KV。'}}
      <div class="diff"><div v-for="(n,i) in delta" :key="i">
        <span class="label">位置 {{511+i}}</span><b :class="{changed:+n>0}">{{ n }}</b>
      </div></div>
    </div>
    <figcaption>数字为缩小宽度的模型各行 logits 最大绝对差。位置 513 在下一次调用单独输入。</figcaption>
  </figure>
</template>

<style scoped>
.shared .label{margin-top:10px}
.steps{margin:6px 0 12px}
.steps>div{display:flex;align-items:center;gap:4px;flex-wrap:wrap;justify-content:space-between;background:var(--soft);padding:6px 9px;margin-top:4px;border-radius:4px;border-inline-start:3px solid var(--active)}
.steps b{color:var(--active)}
.steps .hit{border-color:var(--warn)}
.steps .hit b,.diff .changed{color:var(--warn)}
.steps .line{justify-content:center;background:transparent;color:var(--faint);border:0;font-size:.86em}
.line:before,.line:after{content:'';border-top:1px dashed var(--faint);flex:1}
.diff{display:flex;gap:4px;justify-content:space-around;text-align:center;flex-wrap:wrap;margin-top:8px}
.diff b{display:block;font-size:.97em}
</style>
