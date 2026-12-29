<script setup>
import '../schedule/schedule.css'
import {ref} from 'vue'
const j=ref(2)
const data=[['输入','N₁(x)','x','首层保留原始嵌入，归一化后的主路进入注意力。'],['注意力','a','x','输入还没有与注意力输出相加。'],['相加归一化','N₂(r)','r = x + a','先获得两路之和，再从和中产生新的归一化结果。'],['前馈','f','r','层在这里返回。两项相加才是这一层的完整输出。'],['下层入口','N₁′(y)','y = r + f','下一层使用自己的缩放参数。最后一层之后则是模型末尾的归一化。']]
</script>

<template>
<figure class="ve" data-demo="Residual">
<div class="controls"><button v-for="(s,i) in data" :key="i" @click="j=i" :aria-pressed="j===i">{{s[0]}}</button></div>
<div aria-live="polite">
<div class="pair"><div class="box focus">主路<div style="font-size:1.2em">{{data[j][1]}}</div></div><div class="box label">残差支路<div style="font-size:1.2em">{{data[j][2]}}</div></div></div>
<div class="line">{{data[j][3]}}</div>
</div>
<figcaption>从第一层开始，沿两条张量追到下一层。选择“前馈”可读到函数返回点的状态。</figcaption>
</figure>
</template>
