<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
import results from '../../../../../examples/inference-kernels/scan/results/qwen.json'
const cut=ref(37), mode=ref('lost_conv')
const data=computed(()=>results[cut.value][mode.value])
const series=computed(()=>[...data.value.first_four,data.value.next1,data.value.next4])
const labels=computed(()=>[1,2,3,4].map(i=>cut.value+i).concat([130,133]))
const pct=v=>Number((v*100).toFixed(3))+'%'
</script>
<template>
<figure class="ker restore">
 <div class="panel">
  <div class="top">恢复后每行输出的相对差<span class="label">与同样切分的原请求比较</span></div>
  <div class="options"><button v-for="n in [37,64]" :key="n" @click="cut=n" :aria-pressed="cut===n">已处理 {{n}} 行</button></div>
  <div class="options"><button v-for="(v,k) in {both:'全恢复',lost_conv:'丢卷积历史',lost_state:'丢递推矩阵',oldest_zero:'只清最旧一槽'}" :key="k" :aria-pressed="mode===k" @click="mode=k">{{v}}</button></div>
  <div class="entry" v-for="(v,i) in series" :key="i" :class="{next:i===4}"><span>第 {{labels[i]}} 行</span><div class="strip"><i :style="{width:Math.min(v*200,100)+'%'}"></i></div><span>{{pct(v)}}</span></div>
  <div class="answer" aria-live="polite">第 129 行后，卷积缓存相差 {{pct(data.conv)}}，递推矩阵相差 {{pct(data.state)}}。</div>
 </div>
 <figcaption>上面四行是恢复后同批追加的前四行，下面两行是随后的单步输入。条形全宽为 50%。每行分别取二范数，省略中间位置。</figcaption>
</figure>
</template>
<style scoped>
.entry{display:grid;grid-template-columns:5em minmax(0,1fr) 5em;font-size:13px;gap:7px;align-items:center;margin:6px 0}
.next{border-top:1px solid var(--edge);padding-top:8px}
.entry span:last-child{text-align:right}
</style>
