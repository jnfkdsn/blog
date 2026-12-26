<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const k=ref(2),on=ref(true)
const w=computed(()=>on.value?2**k.value:0)
const share=computed(()=>w.value/(w.value+2))
const mix=computed(()=>[2+3*share.value,1-3*share.value])
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">保持两个局部输出，改变 B 的分数<span class="label">A (2, 1)　B (5, −2)</span></div>
<label class="line">B 的分数为 {{k}} × ln 2<input type="range" min="-4" max="6" v-model.number="k" :disabled="!on"></label>
<div class="options"><button @click="on=!on" :aria-pressed="!on">遮住 B</button><button @click="on=true;k=2">回到 ln 4</button></div>
<svg viewBox="0 0 340 144" role="img" aria-label="合并向量在 A 到 B 的线段上，位置由 B 的质量占比决定">
<path d="M33 13V130M20 65H325" stroke="var(--edge)" fill="none"/>
<path d="M60 28L282 115" stroke="var(--ac)" stroke-width="2"/>
<g fill="var(--text)" font-size="13"><text x="44" y="17">A</text><text x="292" y="122">B</text><text x="186" y="50">各占一半</text></g>
<circle cx="171" cy="71.5" r="5" fill="var(--hint)"/><circle :cx="60+222*share" :cy="28+87*share" fill="var(--amber)" r="7"/>
</svg>
<div class="line"><span>A　{{(100*(1-share)).toFixed(1)}}%</span><span>B　{{(100*share).toFixed(1)}}%</span></div>
<div class="strip" style="background:var(--warm)"><i :style="{width:100*(1-share)+'%'}"></i></div>
<div class="answer" aria-live="polite">合并输出为 ({{mix.map(t=>t.toFixed(3)).join(', ')}})。{{on?'两段的未移位指数和分别为 2 和 '+w+'。':'B 为空，只有 A 参与。'}}</div>
</div><figcaption>灰点对应直接平均两份输出。只有两段指数总量相同，彩色点才会落在中点。</figcaption></figure>
</template>
