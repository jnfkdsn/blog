<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const r=ref(128),dbl=ref(false),a=ref(0)
const cycles=computed(()=>[8*r.value/(dbl.value?2:1),8*r.value*(100-a.value)/100,6*r.value])
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">不同资源给出的周期下界<span class="label">键块宽和头宽均为 128</span></div>
<div class="options"><button v-for="i of [128,256]" :aria-pressed="r===i" @click="r=i">{{i}} 行</button><button :aria-pressed="dbl" @click="dbl=!dbl">假设矩阵吞吐再翻倍</button></div>
<label class="line">移走 {{a}}% 的硬件指数<input type="range" min="0" max="50" step="5" v-model.number="a"></label>
<div v-for="(v,i) of cycles">
<div class="line"><span>{{['矩阵乘加','硬件指数','共享内存读'][i]}}</span><b>{{v.toFixed(1)}}</b></div><div class="strip"><i :style="{width:v/2048*100+'%',background:v===Math.max(...cycles)?'var(--amber)':'var(--ac)'}"></i></div></div>
<div class="answer" aria-live="polite">仅这三项就需要至少 {{Math.ceil(Math.max(...cycles))}} 周期。{{a?'移走的指数还要由其他单元计算，这里只估算剩下三项的下界。':'理想重叠也不能快过最长一项。'}}</div>
</div><figcaption>按论文表 1 的吞吐假设，橙色标出最长项。修改吞吐和工作比例是估算，未包含软件近似、转换和调度的开销。</figcaption></figure>
</template>
