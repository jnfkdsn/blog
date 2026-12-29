<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const trim=ref(false),size=ref(17)
const limit=computed(()=>trim.value?15:17)
const hit=computed(()=>Math.floor(Math.min(size.value-1,limit.value)/16)*16)
</script>

<template>
<figure class="ve vc gen" data-demo="PublishedPage">
<div class="controls"><button :aria-pressed="!trim" @click="trim=false">继续生成</button><button :aria-pressed="trim" @click="trim=true">第二项停止</button></div>
<div aria-live="polite">
<b>首个逻辑页 · 位置 0–15</b>
<div class="digits"><span v-for="j in 16" :key="j" :class="j>limit?'invalid':j<15?'prefix':'draft'">{{j-1}}</span></div>
<div class="box">第二轮发布上限 {{limit}}　{{trim?'位置 15 写过，未发布':'首块可以登记'}}</div></div>
<div class="controls" style="margin-top:12px"><button v-for="v in [16,17]" :key="v" :aria-pressed="size===v" @click="size=v">探测 {{v}} 项</button></div>
<div aria-live="polite" class="lane">查找上限 {{size-1}}　·　{{size===16?'推算':'实测'}}命中 {{hit}} 项</div>
<figcaption>前 14 项属于提示。带虚线的位置虽有写入，已越过发布上限。按每页 16 项计算。</figcaption>
</figure>
</template>
