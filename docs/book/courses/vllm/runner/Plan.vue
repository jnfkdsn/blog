<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const i=ref(0)
const rows=[[[35,33],[0,3,36],[1,2,4,1,2,3]],[[34],[0,1],[1,2,3]],[[35],[0,1],[1,2,3]],[[32],[0,1],[1,2]]]
const b=computed(()=>rows[i.value])
</script>

<template>
<figure class="ve" data-demo="Plan">
<div class="controls"><button v-for="(s,n) in ['第 1 轮','第 2 轮','第 3 轮','整页推演']" :key="s" :aria-pressed="i===n" @click="i=n">{{s}}</button></div>
<div aria-live="polite">
<div class="pair wide-box"><div class="box">查询行偏移 [{{b[1].join(', ')}}]</div><div class="box">页引用偏移 [{{i===0?'0, 3, 6':'0, '+b[2].length}}]</div></div>
<div class="tiles" style="grid-template-columns:repeat(6,1fr)"><span v-for="(p,k) in b[2]" :key="k" :class="i===0&&k<3?'used':'tint'">{{p}}</span></div>
<div v-for="(l,k) in b[0]" :key="k" class="line"><b :class="i===0&&k===0?'label':'focus'">{{i===0&&k===0?'Y':'X'}} · {{l}} 项</b>　末页有效 {{(l-1)%16+1}} 项
<div class="strip"><span v-for="j in 16" :key="j" style="flex:1" :class="j<=(l-1)%16+1?(i===0&&k===0?'history':'solid'):''"></span></div></div>
</div><figcaption>按实测序列长度和块表推导 FlashInfer 的页引用数组。数字格是物理页号，下方条带只画各自的末页。整页选项为补充推演。</figcaption>
</figure>
</template>
