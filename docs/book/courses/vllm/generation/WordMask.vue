<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const next={ '':['c','ca','cat','car'], c:['a','at','ar'], ca:['r','t'], cat:['结束'], car:['结束'] }
const ids={c:66,ca:924,cat:4616,car:6918,a:64,at:266,ar:277,r:81,t:83,'结束':151645}
const pieces=ref([])
const word=computed(()=>pieces.value.filter(x=>x!=='结束').join(''))
const choices=computed(()=>pieces.value.includes('结束')?[]:next[word.value])
</script>

<template>
<figure class="ve vc gen" data-demo="WordMask">
<div class="controls"><button @click="pieces=[]">从头生成</button><button :disabled="!pieces.length" @click="pieces.pop()">撤回一项</button></div>
<div aria-live="polite">
<div class="trace"><b>生成路径</b><span v-if="!pieces.length" class="dim">尚未开始</span><span class="chip mark" v-for="(s,i) in pieces" :key="i">{{s}} · {{ids[s]}}</span></div>
<div class="box"><b>{{word || '空前缀'}}</b>　{{!choices.length?'已终止':word.length===3?'单词完整，尚未终止':'仍需补全'}} · 已选 {{pieces.length}} 项</div>
<div v-if="choices.length" class="trace"><b>下一项</b><button v-for="s in choices" :key="s" @click="pieces.push(s)">{{s}} · {{ids[s]}}</button></div>
</div>
<figcaption>正则 (cat|car) 的可行切分。撤回按词元计。这里按文本前缀合并分支，只指定 151645 为结束标记。</figcaption>
</figure>
</template>
