<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const n=2048,d=64
const r=ref(32),c=ref(64),outer=ref(0)
const size=computed(()=>2*c.value*d+r.value*(2*d+2+c.value))
const t=computed(()=>Math.ceil(n/(outer.value?r.value:c.value)))
const moves=computed(()=>outer.value?[n*d,2*n*d*t.value,0,n*d]:[n*d*t.value,2*n*d,2*n*(d+2)*(t.value-1),n*d])
const total=computed(()=>moves.value.reduce((a,b)=>a+b))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">驻留一块数据后，另一侧要读几遍<span class="label">2048 行 · 宽 64 · 快存 24576 个标量</span></div>
<div class="options"><button v-for="(v,i) of ['固定 K、V 块','固定 Q 块']" :aria-pressed="outer===i" @click="outer=i">{{v}}</button></div>
<label class="line">查询行 r = {{r}}<input type="range" min="16" max="128" step="16" v-model.number="r"></label>
<label class="line">键行 c = {{c}}<input type="range" min="16" max="128" step="16" v-model.number="c"></label>
<div class="metrics"><span>所需容量<b>{{size}}</b></span><span>外层轮数<b>{{t}}</b></span><span>总传输 / Nd<b>{{(total/n/d).toFixed(2)}}</b></span></div>
<div v-for="(m,i) of moves"><div class="line"><span>{{['读取 Q','读取 K、V','部分状态往返','写出 O'][i]}}</span><b>{{m.toLocaleString('en-US')}}</b></div><div class="strip"><i :style="{width:100*m/total+'%'}"></i></div></div>
<div aria-live="polite" class="answer">{{size>24576?'分数块和行状态放不下，这份访问量不能实现。':outer?'每批查询都能独立写完。改变键块大小只改变内层循环和容量需求。':'首轮没有部分状态要读，末轮直接写 O。中间每一道边界都要写出并读回一次状态。'}}</div>
</div><figcaption>按全可见的单头两级存储计数。条长为各项占总传输的比例。内层块不够大时，快存有余量也未必能摊薄外层的反复读取。</figcaption></figure>
</template>
