<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const target=ref(0),n=ref(33),last=ref(false)
const rows=computed(()=>target.value?1:17)
const off=computed(()=>last.value?n.value-rows.value:0)
</script>

<template>
<figure class="ve" data-demo="Isolate">
<div class="controls"><button :aria-pressed="!target" @click="target=0">提示 B 的 17 行</button><button :aria-pressed="!!target" @click="target=1">位置 112 的一行</button></div>
<div class="controls"><button v-for="k in [17,32,33,64]" :key="k" :aria-pressed="n===k" @click="n=k">{{k}} 行</button></div>
<div class="controls"><button :aria-pressed="!last" @click="last=false">居前</button><button :aria-pressed="last" @click="last=true">居后</button></div>
<div aria-live="polite">
<div class="strip" style="gap:1px"><span v-for="k in n" :key="k" :class="k>off&&k<=off+rows?'solid':'history'" :style="{flex:1,opacity:k>off&&k<=off+rows?1:0.14}"></span></div>
<div class="box">实际输入放在第 {{off}}–{{off+rows-1}} 行<br/>与{{target?'默认的 64 行':'n15 的 32 行'}}结果相比，最大绝对差为 <b class="focus">{{target?(n>32?0:0.00390625):(n>32?0.03125:0)}}</b></div>
<div class="line">逐项重现 {{target?(n>32?'VDefault':'VFrom63'):(n>32?'n16':'n15')}} 的首层降维结果</div></div>
<figcaption>这里仅重做降维线性运算。浅色部分是补零行，图中读取的都是实测组合。第二组选项对应下文的提示评分。</figcaption>
</figure>
</template>
