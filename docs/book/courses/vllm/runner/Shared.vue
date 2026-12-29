<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const r=ref(1)
const y=computed(()=>r.value<3)
const p=computed(()=>y.value?r.value+32:r.value-3)
const pages=computed(()=>[1,2,y.value?4:3])
</script>

<template>
<figure class="ve" data-demo="Shared">
<div class="controls"><button v-for="n in [0,1,2,3,18,19,34,35]" :key="n" :aria-pressed="n===r" @click="r=n">行 {{n}}</button></div>
<input type="range" min="0" max="35" v-model.number="r" aria-label="切换查询行"/>
<div aria-live="polite">
<div class="box">{{y?'Y':'X'}} · 第 {{r}} 行 · 位置 {{p}} · 写槽 <b class="focus">{{y?64+r:16+p}}</b></div>
<div v-for="(pg,k) in pages" :key="pg" class="line">
<div class="track"><b>页 {{pg}}</b><span>{{k<2?'共享 · 由 X 写入':'私有尾页'}}</span>可见 {{Math.max(0,Math.min(16,p+1-16*k))}} 项</div>
<div class="strip" style="min-height:14px"><span v-for="u in 16" :key="u" style="flex:1" :class="k*16+u-1===p?'solid':k*16+u-1<p?'history':''"></span></div>
</div>
</div>
<figcaption>沿选中请求的块表展开。绿色是可见前文，蓝色是该行新写入且自身可见的位置。空白位置不参加这次查询。</figcaption>
</figure>
</template>
