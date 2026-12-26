<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const m=ref(33),fixed=ref(false)
const submitted=computed(()=>fixed.value?Math.ceil(m.value/64)*64:m.value)
const extent=computed(()=>32*Math.ceil(submitted.value/32))
const intensity=computed(()=>1/(1/m.value+1/2048+1/4096))
const counts=computed(()=>[m.value,submitted.value-m.value,extent.value-submitted.value])
const notes=['有效行','提交时补齐','块内多覆盖']
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">合并 QKV 投影 <span class="label">K = 2048　N = 4096</span></div>
<div class="options"><button v-for="n in [1,19,32,33,65,128]" :aria-pressed="n===m" @click="m=n">{{n}} 行</button></div>
<label class="line">有效行 {{m}} <input type="range" v-model.number="m" min="1" max="128"></label>
<div class="options"><button v-for="v in [false,true]" :aria-pressed="fixed===v" @click="fixed=v">{{v?'提交时补到 64 的倍数':'按原行数提交'}}</button></div>
<div class="tiles" aria-hidden="true"><div v-for="b in 4" :class="{unused:b*32>extent}">
<i v-for="n in 32" :class="(b-1)*32+n<=m?'on':(b-1)*32+n<=submitted?'extra':'tail'"></i>
</div></div>
<div class="legend"><span v-for="(n,i) in counts"><b :class="['on','extra','tail'][i]"></b>{{notes[i]}} {{n}}</span></div>
<div class="metrics"><span>有效强度¹<b>{{intensity.toFixed(2)}}</b></span><span>提交行数<b>{{submitted}}</b></span><span>覆盖行数<b>{{extent}}</b></span></div>
<div class="answer" aria-live="polite">矩阵指令覆盖 {{extent/32}} 排块。完成的乘加中 {{(100*m/extent).toFixed(1)}}% 贡献给有效输出。</div>
</div><figcaption>每格代表一行，每组 32 格。¹ 按有效行和 BF16 最低读写量计算，单位 FLOP/字节。覆盖率假设所有已启动的块都执行完整矩阵指令。</figcaption></figure>
</template>
<style scoped>
.ker .metrics{grid-template-columns:repeat(3,1fr)}.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin-top:18px}
.tiles div{display:grid;grid-template-columns:repeat(8,1fr);gap:2px}
.tiles i,.legend b{display:block;height:12px;border-radius:2px}
.unused{opacity:.12}
.on{background:var(--ac)}.extra{background:#dc953c}.tail{background:repeating-linear-gradient(135deg,#8195aa 0 2px,transparent 2px 4px);border:1px solid #8195aa}
.legend,.legend span{display:flex;align-items:center;gap:6px 12px;flex-wrap:wrap;font-size:13px;margin:6px 0}
.legend span{gap:4px}.legend b{width:12px}
</style>
