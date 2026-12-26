<script setup>
import {ref,computed} from 'vue'
import '../gpu/panels.css'
const group=ref(true),k=ref(2)
const requests=ref(7)
const blocks=computed(()=>requests.value*(group.value?5:15))
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">一个键值头服务三个查询头<span class="label">点选任一 KV 头</span></div>
<div class="heads"><div v-for="n in 5">
<button :aria-pressed="k===n-1" @click="k=n-1">KV{{n-1}}</button>
<div :class="{together:group,active:k===n-1}"><b v-for="i in 3">Q{{3*n-4+i}}</b></div>
</div></div>
<div class="options"><button v-for="(name,i) in ['逐头','三个头共用']" @click="group=!!i" :aria-pressed="group===!!i">{{name}}</button></div>
<label class="line">{{requests}} 条请求<input v-model.number="requests" type="range" min="1" max="12"></label>
<div class="metrics"><span>主工作块<b>{{blocks}}</b></span><span>逻辑 K、V 读取<b>{{(blocks*2177*256/2**20).toFixed(1)}} MiB</b></span></div>
<div class="answer" aria-live="polite">Q{{k*3}}、Q{{k*3+1}}、Q{{k*3+2}} 都读取 KV{{k}}。{{group?'一个块维护三个独立的归一化常数。':'三个块分别发出加载。'}}</div>
</div><figcaption>框线表示工作块。每条请求历史 2177、宽 64、单段。图中只展开一条请求的头。加载字节按块独立计，未扣除缓存命中。</figcaption></figure>
</template>
<style scoped>
.heads{display:grid;grid-template-columns:repeat(5,1fr);gap:4px;text-align:center;font-size:12px}
.heads button{background:var(--vp-c-bg-soft);width:100%;border-radius:5px;padding:5px 0;min-height:32px;margin-bottom:8px}
.heads button[aria-pressed=true],.active{background:var(--tile);color:var(--ac)}
.heads b{display:block;padding:4px;margin:2px 0}
.heads .together,.heads div:not(.together)>b{border:1px solid var(--edge);border-radius:5px}
.heads .active.together,.heads .active:not(.together)>b{border-color:var(--ac)}
</style>
